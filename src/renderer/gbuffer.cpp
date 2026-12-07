#include "renderer/gbuffer.h"

namespace {

void requireFormat(const Context& ctx, VkFormat format, VkFormatFeatureFlags features,
                   const char* what) {
  VkFormatProperties props;
  vkGetPhysicalDeviceFormatProperties(ctx.gpu.physical_device, format, &props);
  if ((props.optimalTilingFeatures & features) != features) {
    std::fprintf(stderr, "G-buffer %s: format %d lacks required features (have 0x%x, need 0x%x)\n",
                 what, static_cast<int>(format), props.optimalTilingFeatures, features);
    std::abort();
  }
}

}  // namespace

void GBuffer::init(const Context& ctx, VkExtent2D renderExtent) {
  extent = renderExtent;
  const VkFormatFeatureFlags colorFeat =
      VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
  requireFormat(ctx, GB_DEPTH_FORMAT, VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT, "depth");
  requireFormat(ctx, GB_UV_FORMAT, colorFeat, "uv");
  requireFormat(ctx, GB_POSITION_FORMAT, colorFeat, "position");
  requireFormat(ctx, GB_NORMAL_FORMAT, colorFeat, "normal");

  createImages(ctx);

  const VkDevice dev = ctx.device.device;
  VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(glm::mat4)};
  VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  plci.pushConstantRangeCount = 1;
  plci.pPushConstantRanges = &pcr;
  VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &layout));

  VkShaderModule vert = loadShader(dev, SHADER_DIR "gbuffer.vert.spv");
  VkShaderModule frag = loadShader(dev, SHADER_DIR "gbuffer.frag.spv");
  VkPipelineShaderStageCreateInfo stages[2]{};
  stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
  stages[0].module = vert;
  stages[0].pName = "main";
  stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
  stages[1].module = frag;
  stages[1].pName = "main";

  // Binding 0: interleaved Vertex {pos, nrm}. Binding 1: atlas UV.
  VkVertexInputBindingDescription bind[2] = {{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX},
                                             {1, sizeof(glm::vec2), VK_VERTEX_INPUT_RATE_VERTEX}};
  VkVertexInputAttributeDescription attrs[3] = {
      {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, pos)},
      {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, nrm)},
      {2, 1, VK_FORMAT_R32G32_SFLOAT, 0}};
  VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
  vi.vertexBindingDescriptionCount = 2;
  vi.pVertexBindingDescriptions = bind;
  vi.vertexAttributeDescriptionCount = 3;
  vi.pVertexAttributeDescriptions = attrs;
  VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
  ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
  vp.viewportCount = 1;
  vp.scissorCount = 1;
  VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
  rs.polygonMode = VK_POLYGON_MODE_FILL;
  rs.cullMode = VK_CULL_MODE_NONE;  // thin parts / open marching-cubes surfaces: draw both sides
  rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
  rs.lineWidth = 1.0f;
  VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
  ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
  VkPipelineDepthStencilStateCreateInfo dss{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
  dss.depthTestEnable = VK_TRUE;
  dss.depthWriteEnable = VK_TRUE;
  dss.depthCompareOp = VK_COMPARE_OP_LESS;
  VkPipelineColorBlendAttachmentState cba[3]{};  // blending off: we store data, not colour
  for (auto& a : cba) a.colorWriteMask = 0xF;
  VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
  cb.attachmentCount = 3;
  cb.pAttachments = cba;
  VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
  VkPipelineDynamicStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
  ds.dynamicStateCount = 2;
  ds.pDynamicStates = dyn;
  const VkFormat colorFormats[3] = {GB_UV_FORMAT, GB_POSITION_FORMAT, GB_NORMAL_FORMAT};
  VkPipelineRenderingCreateInfo rci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
  rci.colorAttachmentCount = 3;
  rci.pColorAttachmentFormats = colorFormats;
  rci.depthAttachmentFormat = GB_DEPTH_FORMAT;

  VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
  gpci.pNext = &rci;
  gpci.stageCount = 2;
  gpci.pStages = stages;
  gpci.pVertexInputState = &vi;
  gpci.pInputAssemblyState = &ia;
  gpci.pViewportState = &vp;
  gpci.pRasterizationState = &rs;
  gpci.pMultisampleState = &ms;
  gpci.pDepthStencilState = &dss;
  gpci.pColorBlendState = &cb;
  gpci.pDynamicState = &ds;
  gpci.layout = layout;
  VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipeline));
  vkDestroyShaderModule(dev, vert, nullptr);
  vkDestroyShaderModule(dev, frag, nullptr);
}

void GBuffer::createImages(const Context& ctx) {
  // SAMPLED: P5 reads these with texelFetch. TRANSFER_SRC: debug captures / readback checks.
  const VkImageUsageFlags colorUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                       VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  depth = createImage2D(ctx, extent, GB_DEPTH_FORMAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                        VK_IMAGE_ASPECT_DEPTH_BIT);
  uv = createImage2D(ctx, extent, GB_UV_FORMAT, colorUsage);
  position = createImage2D(ctx, extent, GB_POSITION_FORMAT, colorUsage);
  normal = createImage2D(ctx, extent, GB_NORMAL_FORMAT, colorUsage);
}

void GBuffer::destroyImages(const Context& ctx) {
  destroyImage(ctx, depth);
  destroyImage(ctx, uv);
  destroyImage(ctx, position);
  destroyImage(ctx, normal);
}

void GBuffer::resize(const Context& ctx, VkExtent2D renderExtent) {
  // The caller has waited for the device to go idle, so no frame still uses the old images.
  // The pipeline survives: viewport and scissor are dynamic.
  destroyImages(ctx);
  extent = renderExtent;
  createImages(ctx);
}

void GBuffer::destroy(const Context& ctx) {
  const VkDevice dev = ctx.device.device;
  vkDestroyPipeline(dev, pipeline, nullptr);
  vkDestroyPipelineLayout(dev, layout, nullptr);
  destroyImages(ctx);
  pipeline = VK_NULL_HANDLE;
  layout = VK_NULL_HANDLE;
}

void GBuffer::record(VkCommandBuffer cmd, const MeshGpu& mesh, const glm::mat4& viewProj) const {
  const Image* colors[3] = {&uv, &position, &normal};

  // Before P4. Old contents are never needed (everything is cleared), so oldLayout is UNDEFINED.
  // The source scope names every earlier user of these images on this queue: the previous
  // frame's P5 sampled reads and the readback copy (WAR, no access needed) and the previous
  // frame's P4 colour writes (WAW). Same queue, so the barrier's first scope reaches back over
  // earlier submissions.
  for (const Image* img : colors) {
    imageBarrier(cmd, img->image,
                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT |
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
  }
  // Depth is only ever touched by P4 itself: WAW against the previous frame's depth writes. The
  // depth test also reads, and tests run in the early/late fragment-test stages.
  const VkPipelineStageFlags2 depthStages = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                                            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
  imageBarrier(cmd, depth.image, depthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
               depthStages,
               VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                   VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
               VK_IMAGE_ASPECT_DEPTH_BIT);

  VkRenderingAttachmentInfo colorAtt[3]{};
  for (int i = 0; i < 3; ++i) {
    colorAtt[i] = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    colorAtt[i].imageView = colors[i]->view;
    colorAtt[i].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    colorAtt[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;  // 0 everywhere => position.w = 0 = background
    colorAtt[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    colorAtt[i].clearValue.color = {{0.f, 0.f, 0.f, 0.f}};
  }
  VkRenderingAttachmentInfo depthAtt{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
  depthAtt.imageView = depth.view;
  depthAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
  depthAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
  depthAtt.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;  // nothing reads depth after P4
  depthAtt.clearValue.depthStencil = {1.0f, 0};

  VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
  ri.renderArea = {{0, 0}, extent};
  ri.layerCount = 1;
  ri.colorAttachmentCount = 3;
  ri.pColorAttachments = colorAtt;
  ri.pDepthAttachment = &depthAtt;
  vkCmdBeginRendering(cmd, &ri);

  VkViewport viewport{0, 0, static_cast<float>(extent.width), static_cast<float>(extent.height), 0, 1};
  VkRect2D scissor{{0, 0}, extent};
  vkCmdSetViewport(cmd, 0, 1, &viewport);
  vkCmdSetScissor(cmd, 0, 1, &scissor);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
  const VkBuffer vbs[2] = {mesh.vertex.buffer, mesh.uv.buffer};
  const VkDeviceSize offsets[2] = {0, 0};
  vkCmdBindVertexBuffers(cmd, 0, 2, vbs, offsets);
  vkCmdBindIndexBuffer(cmd, mesh.index.buffer, 0, VK_INDEX_TYPE_UINT32);
  vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(glm::mat4), &viewProj);
  vkCmdDrawIndexed(cmd, mesh.indexCount, 1, 0, 0, 0);
  vkCmdEndRendering(cmd);

  // P4 -> P5 (RAW): colour writes must be visible to the compute shader's sampled reads, and
  // the layout changes to what a sampled image needs.
  for (const Image* img : colors) {
    imageBarrier(cmd, img->image, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                 VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  }
}
