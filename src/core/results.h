#pragma once
#include "core/context.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <cstdint>
#include <thread>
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

// Clock, temperature, power and throttle reasons of an NVIDIA GPU right now, read through
// nvidia-smi (no other API exposes them). null for other vendors, a missing nvidia-smi or output
// that does not parse. A laptop GPU at 90 C can run at a tenth of its clock, so every benchmark
// carries this next to its numbers. Reasons are NVML's bit mask: 0x4 power cap, 0x20 thermal.
nlohmann::json queryGpuState(uint32_t vendorId);

// Polls queryGpuState once a second on a background thread while a block of frames runs, so the
// clock is seen *under load* (a single query after the block would find the GPU idle and clocked
// down). stop() returns {samples, sm_clock_mhz{min,median,max}, sm_clock_max_mhz,
// temperature_c{min,max}, throttle_reasons_seen, pstates}, or null if nothing could be read.
class GpuSampler {
 public:
  void start(uint32_t vendorId);
  nlohmann::json stop();
  ~GpuSampler() { stop(); }

 private:
  std::thread thread_;
  std::atomic<bool> running_{false};
  std::vector<nlohmann::json> samples_;  // written by the thread, read after join
};

// Summary of one pass's per-frame GPU times. p95 is nearest-rank.
struct SampleStats {
  size_t count = 0;
  double mean = 0, median = 0, min = 0, max = 0, p95 = 0;
};
SampleStats computeStats(std::vector<double> samples);
nlohmann::json toJson(const SampleStats& s);
