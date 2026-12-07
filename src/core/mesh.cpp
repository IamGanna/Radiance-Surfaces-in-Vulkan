#include "core/mesh.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>

namespace {

bool readFile(const std::string& path, std::vector<char>& data, std::string& err) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) {
    err = "cannot open " + path;
    return false;
  }
  data.resize(static_cast<size_t>(f.tellg()));
  f.seekg(0);
  f.read(data.data(), static_cast<std::streamsize>(data.size()));
  return true;
}

// Cursor over the ASCII body. Tokens are separated by spaces, tabs, CR or LF.
struct Cursor {
  const char* p;
  const char* end;

  void skipWs() {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
  }
  bool nextFloat(float& v) {
    skipWs();
    auto r = std::from_chars(p, end, v);
    if (r.ec != std::errc()) return false;
    p = r.ptr;
    return true;
  }
  bool nextInt(int64_t& v) {
    skipWs();
    auto r = std::from_chars(p, end, v);
    if (r.ec != std::errc()) return false;
    p = r.ptr;
    return true;
  }
};

}  // namespace

bool loadPly(const std::string& path, MeshCpu& out, std::string& err) {
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<char> file;
  if (!readFile(path, file, err)) return false;

  Cursor cur{file.data(), file.data() + file.size()};

  // --- header: must be exactly what INGP writes; anything else is rejected, not guessed.
  static const char* kExpected[] = {
      "ply", "format ascii 1.0",
      "element vertex",  // + count
      "property float x", "property float y", "property float z", "property float nx",
      "property float ny", "property float nz", "property uchar red", "property uchar green",
      "property uchar blue",
      "element face",  // + count
      "property list uchar int vertex_index", "end_header"};
  size_t expect = 0;
  uint64_t vertexCount = 0, faceCount = 0;
  bool done = false;
  while (!done) {
    if (cur.p >= cur.end) {
      err = "header ended before end_header";
      return false;
    }
    const char* eol = static_cast<const char*>(std::memchr(cur.p, '\n', cur.end - cur.p));
    if (!eol) eol = cur.end;
    std::string line(cur.p, eol);
    while (!line.empty() && line.back() == '\r') line.pop_back();
    cur.p = std::min(eol + 1, cur.end);
    if (line.rfind("comment", 0) == 0) continue;

    if (expect >= std::size(kExpected)) {
      err = "unexpected header line: " + line;
      return false;
    }
    const std::string want = kExpected[expect];
    if (want == "element vertex" || want == "element face") {
      if (line.rfind(want + " ", 0) != 0) {
        err = "header: expected '" + want + " <n>', got '" + line + "'";
        return false;
      }
      const uint64_t n = std::strtoull(line.c_str() + want.size() + 1, nullptr, 10);
      (want == "element vertex" ? vertexCount : faceCount) = n;
    } else if (line != want) {
      err = "header: expected '" + want + "', got '" + line + "'";
      return false;
    }
    done = (want == "end_header");
    ++expect;
  }
  if (vertexCount == 0 || faceCount == 0 || vertexCount > UINT32_MAX) {
    err = "header: bad vertex/face count";
    return false;
  }

  // --- vertices
  out.vertices.resize(vertexCount);
  MeshStats& st = out.stats;
  st.bboxMin = glm::vec3(std::numeric_limits<float>::max());
  st.bboxMax = glm::vec3(std::numeric_limits<float>::lowest());
  st.normalLenMin = std::numeric_limits<float>::max();
  st.normalLenMax = 0.f;
  st.zeroNormals = 0;
  for (uint64_t i = 0; i < vertexCount; ++i) {
    float v[6];
    int64_t rgb;
    for (float& x : v) {
      if (!cur.nextFloat(x)) {
        err = "bad float in vertex " + std::to_string(i);
        return false;
      }
    }
    for (int c = 0; c < 3; ++c) {  // colour is ignored, but must be there
      if (!cur.nextInt(rgb)) {
        err = "bad colour in vertex " + std::to_string(i);
        return false;
      }
    }
    // NGP axis order -> NeRF world: (x, y, z) -> (z, x, y).
    const glm::vec3 p(v[2], v[0], v[1]);
    glm::vec3 n(v[5], v[3], v[4]);
    const float len = glm::length(n);
    st.normalLenMin = std::min(st.normalLenMin, len);
    st.normalLenMax = std::max(st.normalLenMax, len);
    if (len > 1e-6f) {
      n /= len;
    } else {
      n = glm::vec3(0.f, 0.f, 1.f);  // degenerate normal in the file; counted, not hidden
      ++st.zeroNormals;
    }
    out.vertices[i] = {p, n};
    st.bboxMin = glm::min(st.bboxMin, p);
    st.bboxMax = glm::max(st.bboxMax, p);
  }

  // --- faces (triangles only)
  out.indices.resize(faceCount * 3);
  for (uint64_t f = 0; f < faceCount; ++f) {
    int64_t n, a, b, c;
    if (!cur.nextInt(n) || !cur.nextInt(a) || !cur.nextInt(b) || !cur.nextInt(c)) {
      err = "bad face " + std::to_string(f);
      return false;
    }
    if (n != 3) {
      err = "face " + std::to_string(f) + " is not a triangle";
      return false;
    }
    if (a < 0 || b < 0 || c < 0 || static_cast<uint64_t>(std::max({a, b, c})) >= vertexCount) {
      err = "face " + std::to_string(f) + " has an index outside the vertex range";
      return false;
    }
    out.indices[f * 3 + 0] = static_cast<uint32_t>(a);
    out.indices[f * 3 + 1] = static_cast<uint32_t>(b);
    out.indices[f * 3 + 2] = static_cast<uint32_t>(c);
  }
  cur.skipWs();
  if (cur.p != cur.end) {
    err = "unexpected data after the last face";
    return false;
  }
  out.uvs.assign(vertexCount, glm::vec2(0.f));  // a PLY has no atlas

  st.parseMs =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return true;
}

namespace {
constexpr uint32_t MESH_BIN_MAGIC = 0x31424D52;  // "RMB1"
}  // namespace

bool saveMeshBin(const std::string& path, const MeshCpu& mesh) {
  std::ofstream f(path, std::ios::binary);
  const uint32_t header[3] = {MESH_BIN_MAGIC, static_cast<uint32_t>(mesh.vertices.size()),
                              static_cast<uint32_t>(mesh.indices.size())};
  f.write(reinterpret_cast<const char*>(header), sizeof(header));
  f.write(reinterpret_cast<const char*>(mesh.vertices.data()), mesh.vertices.size() * sizeof(Vertex));
  f.write(reinterpret_cast<const char*>(mesh.uvs.data()), mesh.uvs.size() * sizeof(glm::vec2));
  f.write(reinterpret_cast<const char*>(mesh.indices.data()), mesh.indices.size() * sizeof(uint32_t));
  return static_cast<bool>(f);
}

bool loadMeshBin(const std::string& path, MeshCpu& out, std::string& err) {
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<char> file;
  if (!readFile(path, file, err)) return false;
  uint32_t header[3];
  if (file.size() < sizeof(header)) {
    err = path + " is too short";
    return false;
  }
  std::memcpy(header, file.data(), sizeof(header));
  const uint64_t nv = header[1], ni = header[2];
  const uint64_t want = sizeof(header) + nv * (sizeof(Vertex) + sizeof(glm::vec2)) + ni * sizeof(uint32_t);
  if (header[0] != MESH_BIN_MAGIC || file.size() != want || nv == 0 || ni == 0 || ni % 3 != 0) {
    err = path + " is not a mesh cache of this version (delete it to rebuild)";
    return false;
  }
  const char* p = file.data() + sizeof(header);
  out.vertices.resize(nv);
  out.uvs.resize(nv);
  out.indices.resize(ni);
  std::memcpy(out.vertices.data(), p, nv * sizeof(Vertex));
  p += nv * sizeof(Vertex);
  std::memcpy(out.uvs.data(), p, nv * sizeof(glm::vec2));
  p += nv * sizeof(glm::vec2);
  std::memcpy(out.indices.data(), p, ni * sizeof(uint32_t));
  for (uint32_t i : out.indices) {
    if (i >= nv) {
      err = path + " has an index outside the vertex range";
      return false;
    }
  }
  out.stats = {};
  out.stats.parseMs =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return true;
}

MeshGpu uploadMesh(const Context& ctx, const MeshCpu& mesh) {
  MeshGpu g;
  g.vertexCount = static_cast<uint32_t>(mesh.vertices.size());
  g.indexCount = static_cast<uint32_t>(mesh.indices.size());
  g.vertex = createDeviceBuffer(ctx, mesh.vertices.data(), mesh.vertices.size() * sizeof(Vertex),
                                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
  g.uv = createDeviceBuffer(ctx, mesh.uvs.data(), mesh.uvs.size() * sizeof(glm::vec2),
                            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
  g.index = createDeviceBuffer(ctx, mesh.indices.data(), mesh.indices.size() * sizeof(uint32_t),
                               VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
  return g;
}

void destroyMesh(const Context& ctx, MeshGpu& mesh) {
  destroyBuffer(ctx, mesh.vertex);
  destroyBuffer(ctx, mesh.uv);
  destroyBuffer(ctx, mesh.index);
  mesh = {};
}
