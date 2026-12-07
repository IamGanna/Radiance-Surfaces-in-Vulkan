#include "renderer/shading.h"

#include <fstream>
#include <vector>

void Shading::init(const Context& ctx, const GBuffer& gb) {
  const VkDevice dev = ctx.device.device;
  extent = gb.extent;
  output = createImage2D(ctx, extent, P5_OUTPUT_FORMAT,
                         VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);

  // Set 0 (frame): bindings 0-2 the G-buffer as sampled images (read with texelFetch, so no
  // sampler and no filtering), binding 3 the output as a storage image.
  VkDescriptorSetLayoutBinding b[4]{};
  for (uint32_t i = 0; i < 3; ++i) {
    b[i] = {i, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  }
  b[3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  VkDescriptorSetLayoutCreateInfo lci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  lci.bindingCount = 4;
  lci.pBindings = b;
  VK_CHECK(vkCreateDescriptorSetLayout(dev, &lci, nullptr, &setLayout));

  VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 3},
                                {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}};
  VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dpci.maxSets = 1;
  dpci.poolSizeCount = 2;
  dpci.pPoolSizes = ps;
  VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &pool));
  VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  dsai.descriptorPool = pool;
  dsai.descriptorSetCount = 1;
  dsai.pSetLayouts = &setLayout;
  VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &set));

  writeDescriptors(ctx, gb);

  VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(P5Params)};
  VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  plci.setLayoutCount = 1;
  plci.pSetLayouts = &setLayout;
  plci.pushConstantRangeCount = 1;
  plci.pPushConstantRanges = &pcr;
  VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &layout));

  VkShaderModule comp = loadShader(dev, SHADER_DIR "shade.comp.spv");
  VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpci.stage.module = comp;
  cpci.stage.pName = "main";
  cpci.layout = layout;
  VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipeline));
  vkDestroyShaderModule(dev, comp, nullptr);
}

void Shading::initPathB(const Context& ctx, const Network& net) {
  const VkDevice dev = ctx.device.device;
  network = &net;
  VkDescriptorSetLayout sets[2] = {setLayout, net.setLayout};
  VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(P5Params)};
  VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  plci.setLayoutCount = 2;
  plci.pSetLayouts = sets;
  plci.pushConstantRangeCount = 1;
  plci.pPushConstantRanges = &pcr;
  VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &layoutB));
  VkShaderModule comp = loadShader(dev, SHADER_DIR "shade_b.comp.spv");
  VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpci.stage.module = comp;
  cpci.stage.pName = "main";
  cpci.layout = layoutB;
  VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipelineB));
  vkDestroyShaderModule(dev, comp, nullptr);
}

bool Shading::initPathA(const Context& ctx, const std::string& bakeFile, std::string& err) {
  const VkDevice dev = ctx.device.device;
  constexpr uint32_t BAKE_MAGIC = 0x31485352;  // "RSH1", src/baker/baker.h
  std::ifstream f(bakeFile, std::ios::binary | std::ios::ate);
  if (!f) {
    err = "cannot open " + bakeFile;
    return false;
  }
  const uint64_t fileBytes = static_cast<uint64_t>(f.tellg());
  uint32_t header[4] = {};
  f.seekg(0);
  f.read(reinterpret_cast<char*>(header), sizeof(header));
  const uint32_t size = header[1];
  const uint64_t layerBytes = static_cast<uint64_t>(size) * size * 8;  // RGBA16F
  // The 7 SH textures come first, then posTex/nrmTex (only for tools/check_bake.py).
  if (!f || header[0] != BAKE_MAGIC || size == 0 || size > 16384 || fileBytes < sizeof(header) + 7 * layerBytes) {
    err = bakeFile + " is not a bake file (app --bake)";
    return false;
  }
  std::vector<char> data(static_cast<size_t>(7 * layerBytes));
  f.read(data.data(), static_cast<std::streamsize>(data.size()));
  if (!f) {
    err = "cannot read " + bakeFile;
    return false;
  }

  // Upload: one device buffer with all 7 layers, then one copy per texture.
  Buffer src = createDeviceBuffer(ctx, data.data(), data.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
  for (Image& img : shTex)
    img = createImage2D(ctx, {size, size}, VK_FORMAT_R16G16B16A16_SFLOAT,
                        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
  VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
  pci.queueFamilyIndex = ctx.queueFamily;
  VkCommandPool cmdPool;
  VK_CHECK(vkCreateCommandPool(dev, &pci, nullptr, &cmdPool));
  VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cai.commandPool = cmdPool;
  cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cai.commandBufferCount = 1;
  VkCommandBuffer cmd;
  VK_CHECK(vkAllocateCommandBuffers(dev, &cai, &cmd));
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
  for (uint32_t t = 0; t < 7; ++t) {
    // New image: nothing to wait for, contents replaced by the copy.
    imageBarrier(cmd, shTex[t].image, VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                 VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkBufferImageCopy region{};
    region.bufferOffset = t * layerBytes;
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {size, size, 1};
    vkCmdCopyBufferToImage(cmd, src.buffer, shTex[t].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    // Copy -> every later P5 (RAW): visible to compute sampled reads, in the layout they need.
    imageBarrier(cmd, shTex[t].image, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  }
  VK_CHECK(vkEndCommandBuffer(cmd));
  VkCommandBufferSubmitInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
  cbi.commandBuffer = cmd;
  VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
  si.commandBufferInfoCount = 1;
  si.pCommandBufferInfos = &cbi;
  VK_CHECK(vkQueueSubmit2(ctx.queue, 1, &si, VK_NULL_HANDLE));
  VK_CHECK(vkQueueWaitIdle(ctx.queue));  // src is destroyed right after
  vkDestroyCommandPool(dev, cmdPool, nullptr);
  destroyBuffer(ctx, src);

  // Bilinear, no mips: P3 dilated the seams for exactly this filter. Clamp: UVs are in [0, 1].
  VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  sci.magFilter = VK_FILTER_LINEAR;
  sci.minFilter = VK_FILTER_LINEAR;
  sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  VK_CHECK(vkCreateSampler(dev, &sci, nullptr, &shSampler));

  VkDescriptorSetLayoutBinding b{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 7, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  VkDescriptorSetLayoutCreateInfo lci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  lci.bindingCount = 1;
  lci.pBindings = &b;
  VK_CHECK(vkCreateDescriptorSetLayout(dev, &lci, nullptr, &setLayoutA));
  VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 7};
  VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dpci.maxSets = 1;
  dpci.poolSizeCount = 1;
  dpci.pPoolSizes = &ps;
  VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &poolA));
  VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  dsai.descriptorPool = poolA;
  dsai.descriptorSetCount = 1;
  dsai.pSetLayouts = &setLayoutA;
  VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &setA));
  VkDescriptorImageInfo ii[7];
  for (uint32_t t = 0; t < 7; ++t) ii[t] = {shSampler, shTex[t].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  w.dstSet = setA;
  w.dstBinding = 0;
  w.descriptorCount = 7;
  w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  w.pImageInfo = ii;
  vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);

  VkDescriptorSetLayout sets[2] = {setLayout, setLayoutA};
  VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(P5Params)};
  VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  plci.setLayoutCount = 2;
  plci.pSetLayouts = sets;
  plci.pushConstantRangeCount = 1;
  plci.pPushConstantRanges = &pcr;
  VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &layoutA));
  VkShaderModule comp = loadShader(dev, SHADER_DIR "shade_a.comp.spv");
  VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpci.stage.module = comp;
  cpci.stage.pName = "main";
  cpci.layout = layoutA;
  VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipelineA));
  vkDestroyShaderModule(dev, comp, nullptr);
  return true;
}

void Shading::writeDescriptors(const Context& ctx, const GBuffer& gbuffer) const {
  // The G-buffer is read in SHADER_READ_ONLY_OPTIMAL (P4 leaves it there); the output stays GENERAL.
  VkDescriptorImageInfo ii[4] = {
      {VK_NULL_HANDLE, gbuffer.uv.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      {VK_NULL_HANDLE, gbuffer.position.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      {VK_NULL_HANDLE, gbuffer.normal.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      {VK_NULL_HANDLE, output.view, VK_IMAGE_LAYOUT_GENERAL}};
  VkWriteDescriptorSet w[4]{};
  for (uint32_t i = 0; i < 4; ++i) {
    w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w[i].dstSet = set;
    w[i].dstBinding = i;
    w[i].descriptorCount = 1;
    w[i].descriptorType =
        i < 3 ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    w[i].pImageInfo = &ii[i];
  }
  vkUpdateDescriptorSets(ctx.device.device, 4, w, 0, nullptr);
}

void Shading::resize(const Context& ctx, const GBuffer& gbuffer) {
  destroyImage(ctx, output);
  extent = gbuffer.extent;
  output = createImage2D(ctx, extent, P5_OUTPUT_FORMAT,
                         VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
  writeDescriptors(ctx, gbuffer);
}

void Shading::destroy(const Context& ctx) {
  const VkDevice dev = ctx.device.device;
  if (pipelineB) vkDestroyPipeline(dev, pipelineB, nullptr);
  if (layoutB) vkDestroyPipelineLayout(dev, layoutB, nullptr);
  pipelineB = VK_NULL_HANDLE;
  layoutB = VK_NULL_HANDLE;
  if (pipelineA) {
    vkDestroyPipeline(dev, pipelineA, nullptr);
    vkDestroyPipelineLayout(dev, layoutA, nullptr);
    vkDestroyDescriptorPool(dev, poolA, nullptr);
    vkDestroyDescriptorSetLayout(dev, setLayoutA, nullptr);
    vkDestroySampler(dev, shSampler, nullptr);
    for (Image& img : shTex) destroyImage(ctx, img);
  }
  pipelineA = VK_NULL_HANDLE;
  layoutA = VK_NULL_HANDLE;
  poolA = VK_NULL_HANDLE;
  setLayoutA = VK_NULL_HANDLE;
  shSampler = VK_NULL_HANDLE;
  vkDestroyPipeline(dev, pipeline, nullptr);
  vkDestroyPipelineLayout(dev, layout, nullptr);
  vkDestroyDescriptorPool(dev, pool, nullptr);
  vkDestroyDescriptorSetLayout(dev, setLayout, nullptr);
  destroyImage(ctx, output);
  pipeline = VK_NULL_HANDLE;
  layout = VK_NULL_HANDLE;
  pool = VK_NULL_HANDLE;
  setLayout = VK_NULL_HANDLE;
}

void Shading::record(VkCommandBuffer cmd, const P5Params& params) const {
  // WAR against the previous frame's P6 fragment-shader read of `output` (same queue, so the
  // first scope covers earlier submissions; a read needs no access mask on the source side).
  // UNDEFINED: every pixel is overwritten, old contents unneeded.
  imageBarrier(cmd, output.image, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_NONE,
               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
  if (params.path == PATH_B && hasPathB()) {
    // The weights and the meta buffer were uploaded once and are never written again, so no
    // barrier is needed for them (the upload waited for the queue to be idle).
    const VkDescriptorSet sets[2] = {set, network->set};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineB);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layoutB, 0, 2, sets, 0, nullptr);
    vkCmdPushConstants(cmd, layoutB, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), &params);
  } else if (params.path == PATH_A && hasPathA()) {
    // The SH textures are read-only after initPathA(), which left them visible to compute reads.
    const VkDescriptorSet sets[2] = {set, setA};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineA);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layoutA, 0, 2, sets, 0, nullptr);
    vkCmdPushConstants(cmd, layoutA, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), &params);
  } else {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), &params);
  }
  // shade_b.comp works in 16x16 groups (shared-memory weights), shade.comp in 8x8.
  const uint32_t g = (params.path == PATH_B && hasPathB()) ? 16 : 8;
  vkCmdDispatch(cmd, (extent.width + g - 1) / g, (extent.height + g - 1) / g, 1);
}
