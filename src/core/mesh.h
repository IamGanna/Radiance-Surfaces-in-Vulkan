#pragma once
#include "core/context.h"

#include <glm/glm.hpp>

#include <cstdint>
#include <string>
#include <vector>

// Mesh as P4 needs it: positions and normals in NeRF world space, triangle list.
// UVs (xatlas) are not here yet; they will be a second vertex binding so this layout stays valid.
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
  std::vector<uint32_t> indices;  // 3 per triangle, PLY winding
  MeshStats stats;
};

// Reads an INGP ASCII PLY (x y z nx ny nz r g b; faces "3 i j k"). INGP's marching-cubes export
// keeps the NGP axis order, so every position and normal is mapped to NeRF world by
// (x, y, z) -> (z, x, y). That is a cyclic permutation: handedness and winding are unchanged.
// Returns false and fills `err` if the file is not exactly the layout this loader expects.
bool loadPly(const std::string& path, MeshCpu& out, std::string& err);

struct MeshGpu {
  Buffer vertex;
  Buffer index;
  uint32_t vertexCount = 0;
  uint32_t indexCount = 0;
};

MeshGpu uploadMesh(const Context& ctx, const MeshCpu& mesh);
void destroyMesh(const Context& ctx, MeshGpu& mesh);
