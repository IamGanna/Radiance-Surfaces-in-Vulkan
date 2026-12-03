#pragma once
// volk must come before GLFW so glfw3.h declares glfwCreateWindowSurface.
#include <volk.h>
#include <GLFW/glfw3.h>
#include <VkBootstrap.h>
#include <vk_mem_alloc.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define VK_CHECK(x)                                                              \
  do {                                                                           \
    VkResult r_ = (x);                                                           \
    if (r_ != VK_SUCCESS) {                                                      \
      std::fprintf(stderr, "%s:%d %s -> VkResult %d\n", __FILE__, __LINE__, #x, \
                   static_cast<int>(r_));                                        \
      std::abort();                                                              \
    }                                                                            \
  } while (0)

// Device, queue, allocator and swapchain. One graphics+compute queue for everything.
struct Context {
  GLFWwindow* window = nullptr;
  vkb::Instance instance;
  VkSurfaceKHR surface = VK_NULL_HANDLE;
  vkb::PhysicalDevice gpu;
  vkb::Device device;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t queueFamily = 0;
  VmaAllocator allocator = VK_NULL_HANDLE;

  vkb::Swapchain swapchain;
  std::vector<VkImage> swapImages;
  std::vector<VkImageView> swapViews;
  bool vsync = true;

  uint32_t validationMessages = 0;  // counted by the debug messenger

  void init(int width, int height, const char* title);
  void createSwapchain();  // (re)creates, reusing the old swapchain handle
  void destroy();
};

struct Image {
  VkImage image = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  VmaAllocation alloc = VK_NULL_HANDLE;
  VkExtent2D extent{};
  VkFormat format = VK_FORMAT_UNDEFINED;
};

Image createImage2D(const Context& ctx, VkExtent2D extent, VkFormat format, VkImageUsageFlags usage,
                    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT);
void destroyImage(const Context& ctx, Image& img);

// One sync2 image barrier on the whole subresource (single mip, single layer) of `aspect`.
void imageBarrier(VkCommandBuffer cmd, VkImage image, VkPipelineStageFlags2 srcStage,
                  VkAccessFlags2 srcAccess, VkPipelineStageFlags2 dstStage,
                  VkAccessFlags2 dstAccess, VkImageLayout oldLayout, VkImageLayout newLayout,
                  VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT);

struct Buffer {
  VkBuffer buffer = VK_NULL_HANDLE;
  VmaAllocation alloc = VK_NULL_HANDLE;
  VkDeviceSize size = 0;
  void* mapped = nullptr;  // only for host-visible buffers (createReadbackBuffer)
};

// Device-local buffer filled from host memory through a staging buffer. Blocks until the copy
// has finished (one-time setup path, not for per-frame use).
Buffer createDeviceBuffer(const Context& ctx, const void* data, VkDeviceSize size,
                          VkBufferUsageFlags usage);
void destroyBuffer(const Context& ctx, Buffer& buf);

// Host-visible, persistently mapped, usable as a copy destination (GPU -> CPU readback). Call
// vmaInvalidateAllocation before reading `mapped`, after the GPU work has finished.
Buffer createReadbackBuffer(const Context& ctx, VkDeviceSize size);

VkShaderModule loadShader(VkDevice device, const std::string& path);
