// Single translation unit for header-only library implementations.
#define VOLK_IMPLEMENTATION
#include <volk.h>

// VMA fetches Vulkan functions through vkGetInstanceProcAddr/vkGetDeviceProcAddr given by volk.
#define VMA_IMPLEMENTATION
#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#include <vk_mem_alloc.h>
