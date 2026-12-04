#pragma once
#include "core/context.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <string>
#include <vector>

// What every results file says about the machine it was produced on (#45). The values come
// from the driver, not from us, so a timing can always be traced back to GPU + driver.
struct GpuInfo {
  std::string name;         // VkPhysicalDeviceProperties::deviceName
  std::string driverName;   // VkPhysicalDeviceVulkan12Properties::driverName
  std::string driverInfo;   // ...::driverInfo, e.g. "616.56" on NVIDIA: the number in our GPU table
  uint32_t driverVersionRaw = 0;  // VkPhysicalDeviceProperties::driverVersion, vendor-encoded
  uint32_t vendorId = 0;
  uint32_t deviceId = 0;
  std::string apiVersion;   // highest Vulkan version the device supports
  std::string os;
  std::string build;        // "Debug" (validation + sync validation on) or "Release"
};

GpuInfo queryGpuInfo(const Context& ctx);
nlohmann::json toJson(const GpuInfo& info);

// Summary of one pass's per-frame GPU times. p95 is nearest-rank.
struct SampleStats {
  size_t count = 0;
  double mean = 0, median = 0, min = 0, max = 0, p95 = 0;
};
SampleStats computeStats(std::vector<double> samples);
nlohmann::json toJson(const SampleStats& s);
