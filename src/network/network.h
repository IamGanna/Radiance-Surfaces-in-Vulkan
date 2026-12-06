#pragma once
#include "core/context.h"

#include <glm/glm.hpp>

#include <string>

// The trained network on the GPU: the weights of network.bin in one float32 storage buffer plus a
// small uniform buffer with what shaders/common/network.glsl needs to find things in it (level
// sizes, matrix offsets, transforms). Both are read-only after load(). Format: docs/network_format.md.

// std140, mirrors NetMeta in shaders/common/network.glsl.
struct NetworkMeta {
  glm::vec4 offsetScale;  // xyz = dataset offset, w = dataset scale
  glm::vec4 aabbMin;
  glm::vec4 aabbMax;
  glm::vec4 levelScale[2];  // 8 per-level scales, 4 per vec4
  struct Level {
    uint32_t resolution, vertices, offset, dense;
  } level[8];
  glm::uvec4 densityOff;  // hidden (64x32), output (16x64)
  glm::uvec4 colorOff;    // layer 0 (64x32), layer 1 (64x64), output (16x64)
  glm::uvec4 flags;       // x = 1: network colour is sRGB-space
};
static_assert(sizeof(NetworkMeta) == 256);

struct Network {
  Buffer weights;  // STORAGE_BUFFER, 4 bytes per parameter
  Buffer meta;     // UNIFORM_BUFFER, NetworkMeta
  VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;  // binding 0 weights, binding 1 meta (compute)
  VkDescriptorPool pool = VK_NULL_HANDLE;
  VkDescriptorSet set = VK_NULL_HANDLE;
  NetworkMeta host{};  // what was uploaded

  // Reads network.json and the binary next to it. Throws std::runtime_error if the file is not
  // the architecture network.glsl implements (it refuses rather than guesses), or is unreadable.
  void load(const Context& ctx, const std::string& jsonPath);
  void destroy(const Context& ctx);
};
