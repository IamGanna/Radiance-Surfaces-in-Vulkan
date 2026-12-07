#include "baker/uv_atlas.h"

#include <xatlas.h>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <vector>

bool buildAtlas(const MeshCpu& in, MeshCpu& out, std::string& err) {
  xatlas::Atlas* atlas = xatlas::Create();
  xatlas::SetProgressCallback(
      atlas,
      [](xatlas::ProgressCategory c, int progress, void*) {
        if (progress % 10 == 0) {
          std::printf("xatlas %s %d%%\n", xatlas::StringForEnum(c), progress);
          std::fflush(stdout);  // shown while it runs, also when stdout is a file
        }
        return true;
      },
      nullptr);
  // xatlas grows charts over each connected group of faces as one job; on the whole noisy
  // marching-cubes surface that did not finish in 30 min. A face's "material" here is the cell of
  // a GRID^3 grid its centre lies in: groups never cross cells, so they are small and run in
  // parallel. The price is a chart seam at every cell border, which P3 dilates like any seam.
  constexpr uint32_t GRID = 8;  // ~5k faces per occupied cell for the 2.7 M triangle mesh
  glm::vec3 lo(1e30f), hi(-1e30f);
  for (const Vertex& v : in.vertices) {
    lo = glm::min(lo, v.pos);
    hi = glm::max(hi, v.pos);
  }
  std::vector<uint32_t> cell(in.indices.size() / 3);
  for (size_t f = 0; f < cell.size(); ++f) {
    const glm::vec3 c = (in.vertices[in.indices[3 * f]].pos + in.vertices[in.indices[3 * f + 1]].pos +
                         in.vertices[in.indices[3 * f + 2]].pos) / 3.f;
    const glm::uvec3 g = glm::min(glm::uvec3((c - lo) / (hi - lo) * float(GRID)), glm::uvec3(GRID - 1));
    cell[f] = g.x + GRID * (g.y + GRID * g.z);
  }
  xatlas::MeshDecl decl;
  decl.faceMaterialData = cell.data();
  decl.vertexCount = static_cast<uint32_t>(in.vertices.size());
  decl.vertexPositionData = &in.vertices[0].pos;
  decl.vertexPositionStride = sizeof(Vertex);
  decl.vertexNormalData = &in.vertices[0].nrm;
  decl.vertexNormalStride = sizeof(Vertex);
  decl.indexCount = static_cast<uint32_t>(in.indices.size());
  decl.indexData = in.indices.data();
  decl.indexFormat = xatlas::IndexFormat::UInt32;
  const xatlas::AddMeshError e = xatlas::AddMesh(atlas, decl);
  if (e != xatlas::AddMeshError::Success) {
    err = std::string("xatlas AddMesh: ") + xatlas::StringForEnum(e);
    xatlas::Destroy(atlas);
    return false;
  }
  xatlas::PackOptions pack;
  pack.resolution = ATLAS_LAYOUT_RESOLUTION;
  pack.padding = ATLAS_PADDING;
  pack.blockAlign = true;  // charts on 4x4 blocks: far fewer places to try, packing is much faster
  xatlas::Generate(atlas, xatlas::ChartOptions(), pack);
  // Path A samples one set of textures: everything must be in one atlas. xatlas may grow it to
  // nearly but not exactly square (8088x8084 for the 512 mesh); dividing u and v by their own size
  // maps it onto the square bake textures with a negligible stretch.
  if (atlas->atlasCount != 1 || atlas->meshCount != 1) {
    err = "xatlas made " + std::to_string(atlas->atlasCount) + " atlases, need one";
    xatlas::Destroy(atlas);
    return false;
  }
  const xatlas::Mesh& m = atlas->meshes[0];
  const glm::vec2 size(static_cast<float>(atlas->width), static_cast<float>(atlas->height));
  out = {};
  out.vertices.resize(m.vertexCount);
  out.uvs.resize(m.vertexCount);
  for (uint32_t i = 0; i < m.vertexCount; ++i) {
    const xatlas::Vertex& v = m.vertexArray[i];
    out.vertices[i] = in.vertices[v.xref];
    out.uvs[i] = glm::vec2(v.uv[0], v.uv[1]) / size;  // (0, 0) if xatlas left it out (atlasIndex -1)
  }
  out.indices.assign(m.indexArray, m.indexArray + m.indexCount);
  // xatlas leaves out faces it cannot chart, such as the zero-area triangles marching cubes makes.
  // They cover no pixel, so they do no harm; their total area shows whether that is all they are.
  size_t skipped = 0;
  double skippedArea = 0.0, area = 0.0;
  for (size_t f = 0; f < out.indices.size(); f += 3) {
    const uint32_t a = out.indices[f], b = out.indices[f + 1], c = out.indices[f + 2];
    const double fa = 0.5 * glm::length(glm::cross(out.vertices[b].pos - out.vertices[a].pos,
                                                   out.vertices[c].pos - out.vertices[a].pos));
    area += fa;
    if (m.vertexArray[a].atlasIndex < 0 || m.vertexArray[b].atlasIndex < 0 || m.vertexArray[c].atlasIndex < 0) {
      ++skipped;
      skippedArea += fa;
    }
  }
  std::printf("xatlas left out %zu faces, %.2e of the surface area\n", skipped, skippedArea / area);
  std::printf("xatlas: %u charts, %u -> %u vertices, %ux%u, %.0f%% of the atlas used\n",
              atlas->chartCount, decl.vertexCount, m.vertexCount, atlas->width, atlas->height,
              100.0 * atlas->utilization[0]);
  xatlas::Destroy(atlas);
  return true;
}

bool loadOrBuildAtlas(MeshCpu& out, std::string& err) {
  if (std::filesystem::exists(ATLAS_MESH_PATH)) return loadMeshBin(ATLAS_MESH_PATH, out, err);
  MeshCpu src;
  if (!loadPly(ATLAS_SOURCE_PATH, src, err)) {
    err = std::string(ATLAS_SOURCE_PATH) + ": " + err;
    return false;
  }
  std::printf("%s not found: building it from %s (%zu triangles), this takes minutes\n",
              ATLAS_MESH_PATH, ATLAS_SOURCE_PATH, src.indices.size() / 3);
  const auto t0 = std::chrono::steady_clock::now();
  if (!buildAtlas(src, out, err)) return false;
  std::printf("xatlas took %.0f s\n",
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  if (!saveMeshBin(ATLAS_MESH_PATH, out)) {
    err = std::string("cannot write ") + ATLAS_MESH_PATH;
    return false;
  }
  return true;
}
