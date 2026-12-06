#include "network/network_test.h"

#include "core/timestamps.h"
#include "network/network.h"

#include <cstdio>
#include <fstream>
#include <vector>

namespace {
// Floats per sample in gpu_out.bin, mirrors STRIDE in shaders/network_test.comp.
constexpr uint32_t STRIDE = 72;
}  // namespace

int runNetworkTest(Context& ctx, const std::string& networkJson, const std::string& dir) {
  const VkDevice dev = ctx.device.device;
  Network net;
  try {
    net.load(ctx, networkJson);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "cannot load the network: %s\n", e.what());
    net.destroy(ctx);
    return 1;
  }

  // inputs.bin: per sample 8 floats = position xyz, 0, direction xyz, 0 (two vec4).
  std::ifstream in(dir + "/inputs.bin", std::ios::binary | std::ios::ate);
  if (!in) {
    std::fprintf(stderr, "cannot open %s/inputs.bin (run tools/check_network.py prepare first)\n",
                 dir.c_str());
    net.destroy(ctx);
    return 1;
  }
  const size_t inBytes = static_cast<size_t>(in.tellg());
  if (inBytes == 0 || inBytes % 32 != 0) {
    std::fprintf(stderr, "inputs.bin must hold N x 8 float32\n");
    net.destroy(ctx);
    return 1;
  }
  std::vector<char> inputs(inBytes);
  in.seekg(0);
  in.read(inputs.data(), static_cast<std::streamsize>(inBytes));
  const uint32_t count = static_cast<uint32_t>(inBytes / 32);
  const VkDeviceSize outBytes = static_cast<VkDeviceSize>(count) * STRIDE * sizeof(float);

  Buffer inBuf = createDeviceBuffer(ctx, inputs.data(), inBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
  const std::vector<char> zeros(static_cast<size_t>(outBytes), 0);
  Buffer outBuf = createDeviceBuffer(ctx, zeros.data(), outBytes,
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
  Buffer readback = createReadbackBuffer(ctx, outBytes);

  // Set 0 = the two data buffers, set 1 = the network (NET_SET 1 in network_test.comp).
  VkDescriptorSetLayoutBinding b[2] = {
      {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
  VkDescriptorSetLayoutCreateInfo lci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  lci.bindingCount = 2;
  lci.pBindings = b;
  VkDescriptorSetLayout ioLayout;
  VK_CHECK(vkCreateDescriptorSetLayout(dev, &lci, nullptr, &ioLayout));
  VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
  VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dpci.maxSets = 1;
  dpci.poolSizeCount = 1;
  dpci.pPoolSizes = &ps;
  VkDescriptorPool pool;
  VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &pool));
  VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  dsai.descriptorPool = pool;
  dsai.descriptorSetCount = 1;
  dsai.pSetLayouts = &ioLayout;
  VkDescriptorSet ioSet;
  VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &ioSet));
  VkDescriptorBufferInfo bi[2] = {{inBuf.buffer, 0, VK_WHOLE_SIZE}, {outBuf.buffer, 0, VK_WHOLE_SIZE}};
  VkWriteDescriptorSet w[2]{};
  for (uint32_t i = 0; i < 2; ++i) {
    w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w[i].dstSet = ioSet;
    w[i].dstBinding = i;
    w[i].descriptorCount = 1;
    w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[i].pBufferInfo = &bi[i];
  }
  vkUpdateDescriptorSets(dev, 2, w, 0, nullptr);

  VkDescriptorSetLayout setLayouts[2] = {ioLayout, net.setLayout};
  VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t)};
  VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  plci.setLayoutCount = 2;
  plci.pSetLayouts = setLayouts;
  plci.pushConstantRangeCount = 1;
  plci.pPushConstantRanges = &pcr;
  VkPipelineLayout layout;
  VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &layout));
  VkShaderModule comp = loadShader(dev, SHADER_DIR "network_test.comp.spv");
  VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpci.stage.module = comp;
  cpci.stage.pName = "main";
  cpci.layout = layout;
  VkPipeline pipeline;
  VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipeline));
  vkDestroyShaderModule(dev, comp, nullptr);

  GpuTimer timer;
  const auto& qf = ctx.gpu.get_queue_families()[ctx.queueFamily];
  timer.init(dev, ctx.gpu.properties.limits.timestampPeriod, qf.timestampValidBits, 1);

  VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  cpi.queueFamilyIndex = ctx.queueFamily;
  VkCommandPool cmdPool;
  VK_CHECK(vkCreateCommandPool(dev, &cpi, nullptr, &cmdPool));
  VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cai.commandPool = cmdPool;
  cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cai.commandBufferCount = 1;
  VkCommandBuffer cmd;
  VK_CHECK(vkAllocateCommandBuffers(dev, &cai, &cmd));

  // Three identical runs: GpuTimer reports a slot's timestamps one use later, so the time printed
  // after the third run is the second one's (the first includes pipeline warm-up).
  for (int run = 0; run < 3; ++run) {
    VK_CHECK(vkResetCommandBuffer(cmd, 0));
    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cmd, &cbi));
    timer.beginFrame(cmd, 0);
    timer.begin(cmd, "network_test");
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    VkDescriptorSet sets[2] = {ioSet, net.set};
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 2, sets, 0, nullptr);
    vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(count), &count);
    vkCmdDispatch(cmd, (count + 255) / 256, 1, 1);
    timer.end(cmd);
    // The shader's writes must be visible to the copy that reads them for the readback.
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &dep);
    VkBufferCopy region{0, 0, outBytes};
    vkCmdCopyBuffer(cmd, outBuf.buffer, readback.buffer, 1, &region);
    // The copy's writes must be made visible to the host read after the wait below; waiting for
    // the queue alone does not do that (same barrier as hostReadBarrier in main.cpp).
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    vkCmdPipelineBarrier2(cmd, &dep);
    VK_CHECK(vkEndCommandBuffer(cmd));
    VkCommandBufferSubmitInfo si{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    si.commandBuffer = cmd;
    VkSubmitInfo2 sub{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    sub.commandBufferInfoCount = 1;
    sub.pCommandBufferInfos = &si;
    VK_CHECK(vkQueueSubmit2(ctx.queue, 1, &sub, VK_NULL_HANDLE));
    // Wait for the GPU to finish this run before the host reads the result or records the next run.
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
  }
  VK_CHECK(vmaInvalidateAllocation(ctx.allocator, readback.alloc, 0, VK_WHOLE_SIZE));
  std::ofstream out(dir + "/gpu_out.bin", std::ios::binary);
  out.write(static_cast<const char*>(readback.mapped), static_cast<std::streamsize>(outBytes));
  out.close();
  std::printf("network_test: %u samples -> %s/gpu_out.bin\n", count, dir.c_str());
  for (const auto& [name, ms] : timer.results())
    std::printf("%-14s %8.3f ms (%.1f us per sample)\n", name.c_str(), ms, ms * 1e3 / count);

  vkDestroyCommandPool(dev, cmdPool, nullptr);
  timer.destroy();
  vkDestroyPipeline(dev, pipeline, nullptr);
  vkDestroyPipelineLayout(dev, layout, nullptr);
  vkDestroyDescriptorPool(dev, pool, nullptr);
  vkDestroyDescriptorSetLayout(dev, ioLayout, nullptr);
  destroyBuffer(ctx, readback);
  destroyBuffer(ctx, outBuf);
  destroyBuffer(ctx, inBuf);
  net.destroy(ctx);
  return out ? 0 : 1;
}
