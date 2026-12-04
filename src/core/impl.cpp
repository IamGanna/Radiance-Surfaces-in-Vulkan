// Single translation unit for header-only library implementations.
#define VOLK_IMPLEMENTATION
#include <volk.h>

// VMA fetches Vulkan functions through vkGetInstanceProcAddr/vkGetDeviceProcAddr given by volk.
#define VMA_IMPLEMENTATION
#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#include <vk_mem_alloc.h>

// PNG writer for --capture-test-views.
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>
