#pragma once
#include "core/context.h"
#include "network/network.h"
#include "renderer/gbuffer.h"

#include <glm/glm.hpp>

// P5 (compute). For now only the debug views of the G-buffer; path A (SH) and path B (network)
// come later and will add descriptor sets 1 and 2 next to the frame set 0 used here. The push
// constant already has the final layout, so they plug in without changing this interface.
enum Path : uint32_t { PATH_A = 0, PATH_B = 1, PATH_DEBUG = 2 };
enum DebugView : uint32_t {
  DEBUG_COVERAGE = 0,
  DEBUG_NORMAL = 1,
  DEBUG_POSITION = 2,
  DEBUG_UV = 3,
  DEBUG_RAMP = 4  // known HDR ramp, used by the P6 check (tools/check_tonemap.py)
};

// 32 bytes, mirrors P5Push in shaders/shade.comp.
struct P5Params {
  glm::vec4 camPos{0.f};  // xyz = camera position, NeRF world
  uint32_t path = PATH_DEBUG;
  uint32_t shDegree = 2;  // 0 (diffuse only), 1, 2: path A only
  uint32_t debugView = DEBUG_NORMAL;
  uint32_t pad = 0;
};
static_assert(sizeof(P5Params) == 32);

// Linear HDR: rgb = radiance, a = coverage. P6 maps it to display colours.
constexpr VkFormat P5_OUTPUT_FORMAT = VK_FORMAT_R16G16B16A16_SFLOAT;

struct Shading {
  Image output;  // same extent as the G-buffer
  VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  VkDescriptorSet set = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkPipeline pipeline = VK_NULL_HANDLE;
  // Path B: shade_b.comp with the network in set 1. Only exists after initPathB().
  VkPipelineLayout layoutB = VK_NULL_HANDLE;
  VkPipeline pipelineB = VK_NULL_HANDLE;
  const Network* network = nullptr;  // owned by the caller, must outlive this object
  VkExtent2D extent{};

  void writeDescriptors(const Context& ctx, const GBuffer& gbuffer) const;

  void init(const Context& ctx, const GBuffer& gbuffer);
  // Makes path B available: builds its pipeline for `net`'s descriptor set layout and remembers
  // the network to bind in record().
  void initPathB(const Context& ctx, const Network& net);
  bool hasPathB() const { return pipelineB != VK_NULL_HANDLE; }
  // Recreates `output` at the G-buffer's (new) extent and rewrites the descriptors. The device
  // must be idle, and the G-buffer must already have been resized.
  void resize(const Context& ctx, const GBuffer& gbuffer);
  void destroy(const Context& ctx);

  // Records P5 including the barrier that makes `output` writable. On return `output` is in
  // GENERAL with the compute writes not yet made visible: the caller (P6) adds that barrier.
  void record(VkCommandBuffer cmd, const P5Params& params) const;
};
