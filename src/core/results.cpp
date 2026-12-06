#include "core/results.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <set>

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

nlohmann::json queryGpuState(uint32_t vendorId) {
  if (vendorId != 0x10DE) return nullptr;
#ifdef _WIN32
  FILE* pipe = _popen("nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,temperature.gpu,power.draw,"
                      "clocks_throttle_reasons.active,pstate --format=csv,noheader,nounits 2>nul", "r");
#else
  FILE* pipe = popen("nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,temperature.gpu,power.draw,"
                     "clocks_throttle_reasons.active,pstate --format=csv,noheader,nounits 2>/dev/null", "r");
#endif
  if (!pipe) return nullptr;
  char buf[512] = {};
  const bool got = std::fgets(buf, sizeof buf, pipe) != nullptr;
#ifdef _WIN32
  _pclose(pipe);
#else
  pclose(pipe);
#endif
  if (!got) return nullptr;

  std::vector<std::string> f;  // "a, b, c" -> fields (first line only: the first NVIDIA GPU)
  std::string cur;
  for (const char* c = buf; *c && *c != 10 && *c != 13; ++c) {
    if (*c == ',') {
      f.push_back(cur);
      cur.clear();
    } else if (!(cur.empty() && *c == ' ')) {
      cur += *c;
    }
  }
  f.push_back(cur);
  if (f.size() != 6) return nullptr;
  auto number = [](const std::string& s, double& v) {
    char* end = nullptr;
    v = std::strtod(s.c_str(), &end);
    return end != s.c_str();
  };
  double clock = 0, clockMax = 0, temp = 0, power = 0;
  if (!number(f[0], clock) || !number(f[1], clockMax) || !number(f[2], temp)) return nullptr;
  nlohmann::json j = {{"sm_clock_mhz", clock}, {"sm_clock_max_mhz", clockMax},
                      {"temperature_c", temp}, {"throttle_reasons", f[4]}, {"pstate", f[5]}};
  j["power_w"] = number(f[3], power) ? nlohmann::json(power) : nlohmann::json(nullptr);
  return j;
}

void GpuSampler::start(uint32_t vendorId) {
  samples_.clear();
  running_ = true;
  thread_ = std::thread([this, vendorId] {
    while (running_) {
      auto s = queryGpuState(vendorId);
      if (!s.is_null()) samples_.push_back(std::move(s));
      for (int i = 0; i < 10 && running_; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
  });
}

nlohmann::json GpuSampler::stop() {
  running_ = false;
  if (thread_.joinable()) thread_.join();
  if (samples_.empty()) return nullptr;
  std::vector<double> clocks, temps;
  std::set<std::string> reasons, pstates;
  unsigned long long mask = 0;
  for (const auto& s : samples_) {
    clocks.push_back(s["sm_clock_mhz"].get<double>());
    temps.push_back(s["temperature_c"].get<double>());
    mask |= std::strtoull(s["throttle_reasons"].get<std::string>().c_str(), nullptr, 16);
    pstates.insert(s["pstate"].get<std::string>());
  }
  std::sort(clocks.begin(), clocks.end());
  char hex[32];
  std::snprintf(hex, sizeof hex, "0x%016llx", mask);
  nlohmann::json j = {
      {"samples", samples_.size()},
      {"sm_clock_mhz", {{"min", clocks.front()}, {"median", clocks[clocks.size() / 2]}, {"max", clocks.back()}}},
      {"sm_clock_max_mhz", samples_.front()["sm_clock_max_mhz"]},
      {"temperature_c", {{"min", *std::min_element(temps.begin(), temps.end())},
                         {"max", *std::max_element(temps.begin(), temps.end())}}},
      {"throttle_reasons_seen", hex},
      {"pstates", std::vector<std::string>(pstates.begin(), pstates.end())}};
  samples_.clear();
  return j;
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
