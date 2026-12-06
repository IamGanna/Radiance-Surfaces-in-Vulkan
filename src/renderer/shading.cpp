#include "renderer/shading.h"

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
  } else {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), &params);
  }
  // shade_b.comp works in 16x16 groups (shared-memory weights), shade.comp in 8x8.
  const uint32_t g = (params.path == PATH_B && hasPathB()) ? 16 : 8;
  vkCmdDispatch(cmd, (extent.width + g - 1) / g, (extent.height + g - 1) / g, 1);
}
