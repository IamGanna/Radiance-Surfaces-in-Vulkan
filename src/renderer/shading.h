#pragma once
#include "core/context.h"
#include "renderer/gbuffer.h"

// P5 (compute). For now only the debug views of the G-buffer; path A (SH) and path B (network)
// come later and will add descriptor sets 1 and 2 next to the frame set 0 used here.
enum DebugView : uint32_t { DEBUG_COVERAGE = 0, DEBUG_NORMAL = 1, DEBUG_POSITION = 2, DEBUG_UV = 3 };

constexpr VkFormat P5_OUTPUT_FORMAT = VK_FORMAT_R8G8B8A8_UNORM;  // debug output; HDR RGBA16F later

struct Shading {
  Image output;  // same extent as the G-buffer
  VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  VkDescriptorSet set = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkExtent2D extent{};

  void writeDescriptors(const Context& ctx, const GBuffer& gbuffer) const;

  void init(const Context& ctx, const GBuffer& gbuffer);
  // Recreates `output` at the G-buffer's (new) extent and rewrites the descriptors. The device
  // must be idle, and the G-buffer must already have been resized.
  void resize(const Context& ctx, const GBuffer& gbuffer);
  void destroy(const Context& ctx);

  // Records P5 including the barrier that makes `output` writable. On return `output` is in
  // GENERAL with the compute writes not yet made visible: the caller (P6) adds that barrier.
  void record(VkCommandBuffer cmd, uint32_t debugView) const;
};
