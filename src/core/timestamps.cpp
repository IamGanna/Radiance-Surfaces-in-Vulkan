#include "core/timestamps.h"

#include <cassert>

void GpuTimer::init(VkDevice device, float timestampPeriodNs, uint32_t validBits,
                    uint32_t framesInFlight, uint32_t maxPasses) {
  device_ = device;
  periodNs_ = timestampPeriodNs;
  mask_ = validBits >= 64 ? ~0ull : ((1ull << validBits) - 1);
  maxPasses_ = maxPasses;
  slots_.resize(framesInFlight);
  for (auto& s : slots_) {
    VkQueryPoolCreateInfo ci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    ci.queryCount = 2 * maxPasses;
    vkCreateQueryPool(device, &ci, nullptr, &s.pool);
  }
}

void GpuTimer::destroy() {
  for (auto& s : slots_) vkDestroyQueryPool(device_, s.pool, nullptr);
  slots_.clear();
}

void GpuTimer::beginFrame(VkCommandBuffer cmd, uint32_t frame) {
  cur_ = &slots_[frame];
  const auto n = static_cast<uint32_t>(cur_->names.size());
  if (n > 0) {
    std::vector<uint64_t> ts(2 * n);
    // No WAIT flag: the fence for this slot has signaled, so the results are ready.
    if (vkGetQueryPoolResults(device_, cur_->pool, 0, 2 * n, ts.size() * sizeof(uint64_t),
                              ts.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
      results_.clear();
      for (uint32_t i = 0; i < n; i++) {
        const uint64_t ticks = ((ts[2 * i + 1] & mask_) - (ts[2 * i] & mask_)) & mask_;
        results_.emplace_back(cur_->names[i], static_cast<double>(ticks) * periodNs_ * 1e-6);
      }
      ++serial_;
    }
  }
  cur_->names.clear();
  vkCmdResetQueryPool(cmd, cur_->pool, 0, 2 * maxPasses_);
}

// ALL_COMMANDS on both ends: the timestamp is written once all earlier commands finish,
// so each pass's interval does not overlap the previous pass's tail.
void GpuTimer::begin(VkCommandBuffer cmd, const char* name) {
  assert(cur_->names.size() < maxPasses_);
  vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, cur_->pool,
                       2 * static_cast<uint32_t>(cur_->names.size()));
  cur_->names.emplace_back(name);
}

void GpuTimer::end(VkCommandBuffer cmd) {
  vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, cur_->pool,
                       2 * static_cast<uint32_t>(cur_->names.size()) - 1);
}
