#include "core/results.h"

#include <algorithm>
#include <cmath>
#include <numeric>

GpuInfo queryGpuInfo(const Context& ctx) {
  VkPhysicalDeviceVulkan12Properties p12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
  VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  p2.pNext = &p12;
  vkGetPhysicalDeviceProperties2(ctx.gpu.physical_device, &p2);
  const VkPhysicalDeviceProperties& p = p2.properties;

  GpuInfo g;
  g.name = p.deviceName;
  g.driverName = p12.driverName;
  g.driverInfo = p12.driverInfo;
  g.driverVersionRaw = p.driverVersion;
  g.vendorId = p.vendorID;
  g.deviceId = p.deviceID;
  g.apiVersion = std::to_string(VK_API_VERSION_MAJOR(p.apiVersion)) + "." +
                 std::to_string(VK_API_VERSION_MINOR(p.apiVersion)) + "." +
                 std::to_string(VK_API_VERSION_PATCH(p.apiVersion));
#if defined(_WIN32)
  g.os = "Windows";
#elif defined(__linux__)
  g.os = "Linux";
#else
  g.os = "other";
#endif
#ifdef NDEBUG
  g.build = "Release";
#else
  g.build = "Debug";
#endif
  return g;
}

nlohmann::json toJson(const GpuInfo& g) {
  return {{"name", g.name},
          {"driver_name", g.driverName},
          {"driver_info", g.driverInfo},
          {"driver_version_raw", g.driverVersionRaw},
          {"vendor_id", g.vendorId},
          {"device_id", g.deviceId},
          {"vulkan_api", g.apiVersion},
          {"os", g.os},
          {"build", g.build}};
}

SampleStats computeStats(std::vector<double> v) {
  SampleStats s;
  s.count = v.size();
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  s.mean = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
  s.min = v.front();
  s.max = v.back();
  const size_t n = v.size();
  s.median = n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
  // Nearest rank: the smallest sample with at least 95 % of the samples at or below it.
  s.p95 = v[static_cast<size_t>(std::ceil(0.95 * static_cast<double>(n))) - 1];
  return s;
}

nlohmann::json toJson(const SampleStats& s) {
  return {{"count", s.count}, {"mean_ms", s.mean}, {"median_ms", s.median},
          {"min_ms", s.min},  {"max_ms", s.max},   {"p95_ms", s.p95}};
}
