#include "core/context.h"

#include <cstring>
#include <fstream>

static VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT,
    const VkDebugUtilsMessengerCallbackDataEXT* data, void* user) {
  auto* ctx = static_cast<Context*>(user);
  ctx->validationMessages++;
  const char* sev = (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) ? "ERROR" : "WARNING";
  std::fprintf(stderr, "[validation %s] %s\n\n", sev, data->pMessage);
  return VK_FALSE;
}

void Context::init(int width, int height, const char* title) {
  if (!glfwInit()) std::abort();
  glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
  window = glfwCreateWindow(width, height, title, nullptr, nullptr);

  VK_CHECK(volkInitialize());

  vkb::InstanceBuilder ib(vkGetInstanceProcAddr);
  ib.set_app_name(title).require_api_version(1, 3, 0);
#ifndef NDEBUG
  // Validation + synchronization validation always on in Debug (course rule).
  ib.enable_validation_layers()
      .add_validation_feature_enable(VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT)
      .set_debug_callback(debugCallback)
      .set_debug_callback_user_data_pointer(this);
#endif
  auto inst = ib.build();
  if (!inst) {
    std::fprintf(stderr, "instance: %s\n", inst.error().message().c_str());
    std::abort();
  }
  instance = inst.value();
  volkLoadInstanceOnly(instance.instance);

  VK_CHECK(glfwCreateWindowSurface(instance.instance, window, nullptr, &surface));

  VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  f13.dynamicRendering = VK_TRUE;
  f13.synchronization2 = VK_TRUE;
  auto phys = vkb::PhysicalDeviceSelector(instance)
                  .set_surface(surface)
                  .set_minimum_version(1, 3)
                  .set_required_features_13(f13)
                  .select();
  if (!phys) {
    std::fprintf(stderr, "gpu: %s\n", phys.error().message().c_str());
    std::abort();
  }
  gpu = phys.value();
  std::printf("GPU: %s\n", gpu.properties.deviceName);

  device = vkb::DeviceBuilder(gpu).build().value();
  volkLoadDevice(device.device);
  queue = device.get_queue(vkb::QueueType::graphics).value();
  queueFamily = device.get_queue_index(vkb::QueueType::graphics).value();

  VmaVulkanFunctions fns{};
  fns.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
  fns.vkGetDeviceProcAddr = vkGetDeviceProcAddr;
  VmaAllocatorCreateInfo aci{};
  aci.vulkanApiVersion = VK_API_VERSION_1_3;
  aci.physicalDevice = gpu.physical_device;
  aci.device = device.device;
  aci.instance = instance.instance;
  aci.pVulkanFunctions = &fns;
  VK_CHECK(vmaCreateAllocator(&aci, &allocator));

  createSwapchain();
}

void Context::createSwapchain() {
  vkb::SwapchainBuilder sb(device);
  sb.set_old_swapchain(swapchain)
      .set_desired_format({VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR})
      .add_image_usage_flags(VK_IMAGE_USAGE_TRANSFER_DST_BIT);
  if (vsync) {
    sb.set_desired_present_mode(VK_PRESENT_MODE_FIFO_KHR);
  } else {
    // Timings are reported with vsync off: prefer IMMEDIATE, then MAILBOX, else FIFO.
    sb.set_desired_present_mode(VK_PRESENT_MODE_IMMEDIATE_KHR)
        .add_fallback_present_mode(VK_PRESENT_MODE_MAILBOX_KHR)
        .add_fallback_present_mode(VK_PRESENT_MODE_FIFO_KHR);
  }
  int w = 0, h = 0;
  glfwGetFramebufferSize(window, &w, &h);
  sb.set_desired_extent(static_cast<uint32_t>(w), static_cast<uint32_t>(h));
  auto sc = sb.build();
  if (!sc) {
    std::fprintf(stderr, "swapchain: %s\n", sc.error().message().c_str());
    std::abort();
  }
  // Caller has waited for the device to go idle, so the old views/swapchain are unused.
  swapchain.destroy_image_views(swapViews);
  vkb::destroy_swapchain(swapchain);
  swapchain = sc.value();
  swapImages = swapchain.get_images().value();
  swapViews = swapchain.get_image_views().value();
}

void Context::destroy() {
  swapchain.destroy_image_views(swapViews);
  vkb::destroy_swapchain(swapchain);
  vmaDestroyAllocator(allocator);
  vkb::destroy_device(device);
  vkb::destroy_surface(instance, surface);
  vkb::destroy_instance(instance);
  glfwDestroyWindow(window);
  glfwTerminate();
}

Image createImage2D(const Context& ctx, VkExtent2D extent, VkFormat format, VkImageUsageFlags usage,
                    VkImageAspectFlags aspect) {
  Image img;
  img.extent = extent;
  img.format = format;
  VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ici.imageType = VK_IMAGE_TYPE_2D;
  ici.format = format;
  ici.extent = {extent.width, extent.height, 1};
  ici.mipLevels = 1;
  ici.arrayLayers = 1;
  ici.samples = VK_SAMPLE_COUNT_1_BIT;
  ici.tiling = VK_IMAGE_TILING_OPTIMAL;
  ici.usage = usage;
  VmaAllocationCreateInfo aci{};
  aci.usage = VMA_MEMORY_USAGE_AUTO;
  VK_CHECK(vmaCreateImage(ctx.allocator, &ici, &aci, &img.image, &img.alloc, nullptr));

  VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vci.image = img.image;
  vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
  vci.format = format;
  vci.subresourceRange = {aspect, 0, 1, 0, 1};
  VK_CHECK(vkCreateImageView(ctx.device.device, &vci, nullptr, &img.view));
  return img;
}

void destroyImage(const Context& ctx, Image& img) {
  vkDestroyImageView(ctx.device.device, img.view, nullptr);
  vmaDestroyImage(ctx.allocator, img.image, img.alloc);
  img = {};
}

void imageBarrier(VkCommandBuffer cmd, VkImage image, VkPipelineStageFlags2 srcStage,
                  VkAccessFlags2 srcAccess, VkPipelineStageFlags2 dstStage,
                  VkAccessFlags2 dstAccess, VkImageLayout oldLayout, VkImageLayout newLayout,
                  VkImageAspectFlags aspect) {
  VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
  b.srcStageMask = srcStage;
  b.srcAccessMask = srcAccess;
  b.dstStageMask = dstStage;
  b.dstAccessMask = dstAccess;
  b.oldLayout = oldLayout;
  b.newLayout = newLayout;
  b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.image = image;
  b.subresourceRange = {aspect, 0, 1, 0, 1};
  VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  dep.imageMemoryBarrierCount = 1;
  dep.pImageMemoryBarriers = &b;
  vkCmdPipelineBarrier2(cmd, &dep);
}

Buffer createDeviceBuffer(const Context& ctx, const void* data, VkDeviceSize size,
                          VkBufferUsageFlags usage) {
  const VkDevice dev = ctx.device.device;
  Buffer dst;
  dst.size = size;
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bci.size = size;
  bci.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VmaAllocationCreateInfo aci{};
  aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  VK_CHECK(vmaCreateBuffer(ctx.allocator, &bci, &aci, &dst.buffer, &dst.alloc, nullptr));

  Buffer stage;
  VkBufferCreateInfo sci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  sci.size = size;
  sci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
  VmaAllocationCreateInfo saci{};
  saci.usage = VMA_MEMORY_USAGE_AUTO;
  saci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
               VMA_ALLOCATION_CREATE_MAPPED_BIT;
  VmaAllocationInfo info{};
  VK_CHECK(vmaCreateBuffer(ctx.allocator, &sci, &saci, &stage.buffer, &stage.alloc, &info));
  std::memcpy(info.pMappedData, data, static_cast<size_t>(size));
  VK_CHECK(vmaFlushAllocation(ctx.allocator, stage.alloc, 0, VK_WHOLE_SIZE));

  VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
  pci.queueFamilyIndex = ctx.queueFamily;
  VkCommandPool pool;
  VK_CHECK(vkCreateCommandPool(dev, &pci, nullptr, &pool));
  VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cai.commandPool = pool;
  cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cai.commandBufferCount = 1;
  VkCommandBuffer cmd;
  VK_CHECK(vkAllocateCommandBuffers(dev, &cai, &cmd));
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
  VkBufferCopy region{0, 0, size};
  vkCmdCopyBuffer(cmd, stage.buffer, dst.buffer, 1, &region);
  VK_CHECK(vkEndCommandBuffer(cmd));
  VkCommandBufferSubmitInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
  cbi.commandBuffer = cmd;
  VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
  si.commandBufferInfoCount = 1;
  si.pCommandBufferInfos = &cbi;
  // vkQueueWaitIdle makes the copy visible to every later submission on this queue, so no
  // barrier is needed on the destination buffer: later reads are ordered after this wait.
  VK_CHECK(vkQueueSubmit2(ctx.queue, 1, &si, VK_NULL_HANDLE));
  VK_CHECK(vkQueueWaitIdle(ctx.queue));

  vkDestroyCommandPool(dev, pool, nullptr);
  destroyBuffer(ctx, stage);
  return dst;
}

void destroyBuffer(const Context& ctx, Buffer& buf) {
  vmaDestroyBuffer(ctx.allocator, buf.buffer, buf.alloc);
  buf = {};
}

Buffer createReadbackBuffer(const Context& ctx, VkDeviceSize size) {
  Buffer b;
  b.size = size;
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bci.size = size;
  bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VmaAllocationCreateInfo aci{};
  aci.usage = VMA_MEMORY_USAGE_AUTO;
  aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
  VmaAllocationInfo info{};
  VK_CHECK(vmaCreateBuffer(ctx.allocator, &bci, &aci, &b.buffer, &b.alloc, &info));
  b.mapped = info.pMappedData;
  return b;
}

VkShaderModule loadShader(VkDevice device, const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) {
    std::fprintf(stderr, "cannot open shader %s\n", path.c_str());
    std::abort();
  }
  std::vector<char> code(static_cast<size_t>(f.tellg()));
  f.seekg(0);
  f.read(code.data(), static_cast<std::streamsize>(code.size()));
  VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  ci.codeSize = code.size();
  ci.pCode = reinterpret_cast<const uint32_t*>(code.data());
  VkShaderModule m;
  VK_CHECK(vkCreateShaderModule(device, &ci, nullptr, &m));
  return m;
}
