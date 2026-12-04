#pragma once
#include "core/context.h"

// P6 (graphics): fullscreen pass that turns the linear HDR image of P5 into display colours.
// The caller owns the rendering scope (so ImGui can be drawn in the same one); this class owns
// the pipelines, the sampler and the descriptor of the HDR source.
enum TonemapMode : uint32_t { TONEMAP_CLAMP = 0, TONEMAP_REINHARD = 1 };

// 16 bytes, mirrors P6Push in shaders/tonemap.frag.
struct TonemapParams {
  float exposure = 0.f;  // EV
  uint32_t mode = TONEMAP_CLAMP;
  uint32_t encode = 1;  // 0 = pass data through (debug views), see the shader
  uint32_t pad = 0;
};
static_assert(sizeof(TonemapParams) == 16);

// Offscreen target used by the evaluation captures: the same pass, 8-bit RGBA, so what is saved
// is exactly what the shader would put on screen.
constexpr VkFormat CAPTURE_FORMAT = VK_FORMAT_R8G8B8A8_UNORM;

// Largest rectangle with the aspect ratio of `src` that fits `dst`, centred.
VkRect2D fitRect(VkExtent2D src, VkExtent2D dst);

struct Tonemap {
  VkSampler sampler = VK_NULL_HANDLE;
  VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  VkDescriptorSet set = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkPipeline pipelineSwapchain = VK_NULL_HANDLE;  // colour format of the swapchain
  VkPipeline pipelineCapture = VK_NULL_HANDLE;    // CAPTURE_FORMAT

  void init(const Context& ctx, VkFormat swapchainFormat);
  // Points the descriptor at the HDR image (read in SHADER_READ_ONLY_OPTIMAL). Call again after
  // the image is recreated; the device must be idle.
  void setSource(const Context& ctx, VkImageView hdr);
  void destroy(const Context& ctx);

  // Binds and draws inside an active rendering scope. The viewport and scissor are `rect`.
  void draw(VkCommandBuffer cmd, bool offscreen, VkRect2D rect, const TonemapParams& params) const;
};
