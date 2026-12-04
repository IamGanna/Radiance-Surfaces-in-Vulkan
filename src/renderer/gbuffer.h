#pragma once
#include "core/context.h"
#include "core/mesh.h"

#include <glm/glm.hpp>

// P4 G-buffer attachments. Formats are chosen per attachment:
//  - uv is UNORM16, not the proposal's RG16F: a half float has a step of 2^-11 in [0.5, 1),
//    about 2 texels of a 4096 atlas, so path A would sample the wrong texel. UNORM16 has a
//    uniform step of 1/65535. Atlas UVs are in [0, 1], so UNORM's clamping costs nothing.
//  - position (world, can be negative, fed to the hash grid in path B) and normal ([-1, 1])
//    must be float formats: UNORM would clamp them to [0, 1].
constexpr VkFormat GB_DEPTH_FORMAT = VK_FORMAT_D32_SFLOAT;
constexpr VkFormat GB_UV_FORMAT = VK_FORMAT_R16G16_UNORM;
constexpr VkFormat GB_POSITION_FORMAT = VK_FORMAT_R32G32B32A32_SFLOAT;  // w = 1 covered, 0 background
constexpr VkFormat GB_NORMAL_FORMAT = VK_FORMAT_R16G16B16A16_SFLOAT;

struct GBuffer {
  VkExtent2D extent{};
  Image depth, uv, position, normal;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkPipeline pipeline = VK_NULL_HANDLE;

  // Aborts if a format is unsupported.
  void init(const Context& ctx, VkExtent2D renderExtent);
  // Recreates the images at a new extent (the pipeline is kept). The device must be idle.
  void resize(const Context& ctx, VkExtent2D renderExtent);
  void destroy(const Context& ctx);

  void createImages(const Context& ctx);
  void destroyImages(const Context& ctx);

  // Records P4 including the barriers around it. On return uv/position/normal are in
  // SHADER_READ_ONLY_OPTIMAL and visible to compute-shader sampled reads.
  void record(VkCommandBuffer cmd, const MeshGpu& mesh, const glm::mat4& viewProj) const;
};
