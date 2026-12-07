#pragma once
#include "core/context.h"

#include <glm/glm.hpp>

#include <cstdint>
#include <string>
#include <vector>

// Mesh as P1 and P4 need it: positions and normals in NeRF world space, triangle list, and atlas
// UVs as a second vertex buffer (binding 1), so this layout stays as it was.
struct Vertex {
  glm::vec3 pos;
  glm::vec3 nrm;
};
static_assert(sizeof(Vertex) == 24, "Vertex is uploaded as-is and read as two vec3");

// Numbers printed by `app --mesh-info`, checked against tools/check_mesh_load.py.
struct MeshStats {
  glm::vec3 bboxMin{0.f}, bboxMax{0.f};  // NeRF world, after the axis swap
  float normalLenMin = 0.f, normalLenMax = 0.f;  // length of the normals as stored in the file
  uint32_t zeroNormals = 0;
  double parseMs = 0.0;
};

struct MeshCpu {
  std::vector<Vertex> vertices;
  std::vector<glm::vec2> uvs;     // one per vertex, atlas UV in [0, 1]; all 0 for a mesh without atlas
  std::vector<uint32_t> indices;  // 3 per triangle, PLY winding
  MeshStats stats;
};

// Reads an INGP ASCII PLY (x y z nx ny nz r g b; faces "3 i j k"). INGP's marching-cubes export
// keeps the NGP axis order, so every position and normal is mapped to NeRF world by
// (x, y, z) -> (z, x, y). That is a cyclic permutation: handedness and winding are unchanged.
// Returns false and fills `err` if the file is not exactly the layout this loader expects.
bool loadPly(const std::string& path, MeshCpu& out, std::string& err);

// The atlas mesh (xatlas output, see src/baker/uv_atlas.h) cached as raw little-endian data:
// uint32 magic "RMB1", vertex count, index count, then the vertices, the UVs and the indices as
// they are in MeshCpu. Only `stats.parseMs` is filled on load.
bool saveMeshBin(const std::string& path, const MeshCpu& mesh);
bool loadMeshBin(const std::string& path, MeshCpu& out, std::string& err);

struct MeshGpu {
  Buffer vertex;
  Buffer uv;
  Buffer index;
  uint32_t vertexCount = 0;
  uint32_t indexCount = 0;
};

MeshGpu uploadMesh(const Context& ctx, const MeshCpu& mesh);
void destroyMesh(const Context& ctx, MeshGpu& mesh);
