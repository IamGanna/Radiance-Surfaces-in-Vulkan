#pragma once
#include <volk.h>

#include <string>
#include <utility>
#include <vector>

// Per-pass GPU timing with one query pool per frame in flight. A slot's results are read
// right after its fence is waited on, so readback never stalls (the numbers shown are from
// the last time that slot ran, i.e. framesInFlight frames ago).
class GpuTimer {
 public:
  void init(VkDevice device, float timestampPeriodNs, uint32_t validBits, uint32_t framesInFlight,
            uint32_t maxPasses = 16);
  void destroy();

  // Call after the slot's fence wait, at the start of recording: reads old results, resets queries.
  void beginFrame(VkCommandBuffer cmd, uint32_t frame);
  void begin(VkCommandBuffer cmd, const char* name);
  void end(VkCommandBuffer cmd);

  const std::vector<std::pair<std::string, double>>& results() const { return results_; }
  // Increases every time `results()` is refreshed (once per recorded frame, from the third
  // frame on). A benchmark compares it before and after a frame to take each measurement once.
  uint64_t resultsSerial() const { return serial_; }

 private:
  struct Slot {
    VkQueryPool pool = VK_NULL_HANDLE;
    std::vector<std::string> names;
  };
  VkDevice device_ = VK_NULL_HANDLE;
  double periodNs_ = 1.0;
  uint64_t mask_ = ~0ull;
  uint32_t maxPasses_ = 0;
  std::vector<Slot> slots_;
  Slot* cur_ = nullptr;
  std::vector<std::pair<std::string, double>> results_;  // name, ms
  uint64_t serial_ = 0;
};
