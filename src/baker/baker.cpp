#include "baker/baker.h"

#include "baker/uv_atlas.h"
#include "core/mesh.h"
#include "core/timestamps.h"
#include "network/network.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <map>

namespace {

constexpr uint32_t SH_TEXTURES = 7;  // mirrors shaders/common/sh.glsl
constexpr VkFormat POS_FORMAT = VK_FORMAT_R32G32B32A32_SFLOAT;
constexpr VkFormat NRM_FORMAT = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr VkFormat SH_FORMAT = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr uint32_t BAKE_MAGIC = 0x31485352;  // "RSH1"

// 16 bytes, mirrors Push in shaders/bake_sh.comp and shaders/dilate.comp.
struct BakePush {
  uint32_t rowOffset, dirs, degree, radius;
};

void memoryBarrier(VkCommandBuffer cmd, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                   VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
  VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  mb.srcStageMask = srcStage;
  mb.srcAccessMask = srcAccess;
  mb.dstStageMask = dstStage;
  mb.dstAccessMask = dstAccess;
  VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  dep.memoryBarrierCount = 1;
  dep.pMemoryBarriers = &mb;
  vkCmdPipelineBarrier2(cmd, &dep);
}

VkPipeline createComputePipeline(VkDevice dev, VkPipelineLayout layout, const char* spv) {
  VkShaderModule comp = loadShader(dev, spv);
  VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpci.stage.module = comp;
  cpci.stage.pName = "main";
  cpci.layout = layout;
  VkPipeline pipeline;
  VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipeline));
  vkDestroyShaderModule(dev, comp, nullptr);
  return pipeline;
}

// P1: the mesh's vertex layout (as in P4), two colour attachments, no depth.
VkPipeline createP1Pipeline(VkDevice dev, VkPipelineLayout layout) {
  VkShaderModule vert = loadShader(dev, SHADER_DIR "uv_raster.vert.spv");
  VkShaderModule frag = loadShader(dev, SHADER_DIR "uv_raster.frag.spv");
  VkPipelineShaderStageCreateInfo stages[2]{};
  stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
  stages[0].module = vert;
  stages[0].pName = "main";
  stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
  stages[1].module = frag;
  stages[1].pName = "main";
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
  rs.cullMode = VK_CULL_MODE_NONE;  // a chart may be mirrored in the atlas, which flips its winding
  rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
  rs.lineWidth = 1.0f;
  VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
  ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
  VkPipelineColorBlendAttachmentState cba[2]{};  // blending off: we store data, not colour
  for (auto& a : cba) a.colorWriteMask = 0xF;
  VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
  cb.attachmentCount = 2;
  cb.pAttachments = cba;
  VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
  VkPipelineDynamicStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
  ds.dynamicStateCount = 2;
  ds.pDynamicStates = dyn;
  const VkFormat formats[2] = {POS_FORMAT, NRM_FORMAT};
  VkPipelineRenderingCreateInfo rci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
  rci.colorAttachmentCount = 2;
  rci.pColorAttachmentFormats = formats;
  VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
  gpci.pNext = &rci;
  gpci.stageCount = 2;
  gpci.pStages = stages;
  gpci.pVertexInputState = &vi;
  gpci.pInputAssemblyState = &ia;
  gpci.pViewportState = &vp;
  gpci.pRasterizationState = &rs;
  gpci.pMultisampleState = &ms;
  gpci.pColorBlendState = &cb;
  gpci.pDynamicState = &ds;
  gpci.layout = layout;
  VkPipeline pipeline;
  VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipeline));
  vkDestroyShaderModule(dev, vert, nullptr);
  vkDestroyShaderModule(dev, frag, nullptr);
  return pipeline;
}

}  // namespace

std::string bakePath(uint32_t atlas, uint32_t degree, uint32_t dirs) {
  return "data/lego/sh_" + std::to_string(atlas) + "_d" + std::to_string(degree) +
         (dirs == 64 ? "" : "_n" + std::to_string(dirs)) + ".bin";
}

int runBake(Context& ctx, const std::string& networkJson, const BakeOptions& opt) {
  const VkDevice dev = ctx.device.device;
  MeshCpu cpu;
  std::string err;
  if (!loadOrBuildAtlas(cpu, err)) {
    std::fprintf(stderr, "atlas: %s\n", err.c_str());
    return 1;
  }
  std::printf("atlas mesh: %zu vertices, %zu triangles\n", cpu.vertices.size(), cpu.indices.size() / 3);
  Network net;
  try {
    net.load(ctx, networkJson);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "cannot load the network: %s\n", e.what());
    net.destroy(ctx);
    return 1;
  }
  const std::string outPath = bakePath(opt.atlas, opt.degree, opt.dirs);
  std::ofstream out(outPath, std::ios::binary);
  if (!out) {
    std::fprintf(stderr, "cannot write %s\n", outPath.c_str());
    net.destroy(ctx);
    return 1;
  }

  MeshGpu mesh = uploadMesh(ctx, cpu);
  const VkExtent2D extent{opt.atlas, opt.atlas};
  const VkImageUsageFlags p1Usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  Image pos = createImage2D(ctx, extent, POS_FORMAT, p1Usage);
  Image nrm = createImage2D(ctx, extent, NRM_FORMAT, p1Usage);
  Image sh[SH_TEXTURES];
  for (Image& img : sh)
    img = createImage2D(ctx, extent, SH_FORMAT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

  // Set 0 (P2 and P3): P1's output as sampled images (texelFetch, no sampler), the SH textures as
  // an array of 7 storage images.
  VkDescriptorSetLayoutBinding b[3] = {
      {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, SH_TEXTURES, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
  VkDescriptorSetLayoutCreateInfo lci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  lci.bindingCount = 3;
  lci.pBindings = b;
  VkDescriptorSetLayout setLayout;
  VK_CHECK(vkCreateDescriptorSetLayout(dev, &lci, nullptr, &setLayout));
  VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2},
                                {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, SH_TEXTURES}};
  VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dpci.maxSets = 1;
  dpci.poolSizeCount = 2;
  dpci.pPoolSizes = ps;
  VkDescriptorPool pool;
  VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &pool));
  VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  dsai.descriptorPool = pool;
  dsai.descriptorSetCount = 1;
  dsai.pSetLayouts = &setLayout;
  VkDescriptorSet set;
  VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &set));
  VkDescriptorImageInfo ii[2 + SH_TEXTURES];
  ii[0] = {VK_NULL_HANDLE, pos.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  ii[1] = {VK_NULL_HANDLE, nrm.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  for (uint32_t t = 0; t < SH_TEXTURES; ++t) ii[2 + t] = {VK_NULL_HANDLE, sh[t].view, VK_IMAGE_LAYOUT_GENERAL};
  VkWriteDescriptorSet w[3]{};
  for (uint32_t i = 0; i < 3; ++i) {
    w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w[i].dstSet = set;
    w[i].dstBinding = i;
    w[i].descriptorCount = b[i].descriptorCount;
    w[i].descriptorType = b[i].descriptorType;
    w[i].pImageInfo = &ii[i];
  }
  vkUpdateDescriptorSets(dev, 3, w, 0, nullptr);

  // P2 and P3 share one layout: set 0 above, set 1 the network (P3 does not use it, which a layout
  // allows), one push-constant block.
  VkDescriptorSetLayout setLayouts[2] = {setLayout, net.setLayout};
  VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(BakePush)};
  VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  plci.setLayoutCount = 2;
  plci.pSetLayouts = setLayouts;
  plci.pushConstantRangeCount = 1;
  plci.pPushConstantRanges = &pcr;
  VkPipelineLayout computeLayout;
  VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &computeLayout));
  VkPipeline p2 = createComputePipeline(dev, computeLayout, SHADER_DIR "bake_sh.comp.spv");
  VkPipeline p3 = createComputePipeline(dev, computeLayout, SHADER_DIR "dilate.comp.spv");
  VkPipelineLayoutCreateInfo p1lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};  // P1 has no inputs
  VkPipelineLayout p1Layout;
  VK_CHECK(vkCreatePipelineLayout(dev, &p1lci, nullptr, &p1Layout));
  VkPipeline p1 = createP1Pipeline(dev, p1Layout);

  GpuTimer timer;
  const auto& qf = ctx.gpu.get_queue_families()[ctx.queueFamily];
  timer.init(dev, ctx.gpu.properties.limits.timestampPeriod, qf.timestampValidBits, 1, 4);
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

  // Every step is its own submission, waited for before the next one. GpuTimer hands out a
  // submission's timestamps at the next beginFrame, so each submission collects the previous
  // one's; P2's chunks add up.
  std::map<std::string, double> passMs;
  auto submit = [&](const auto& record) {
    VK_CHECK(vkResetCommandBuffer(cmd, 0));
    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cmd, &cbi));
    const uint64_t serial = timer.resultsSerial();
    timer.beginFrame(cmd, 0);
    if (timer.resultsSerial() != serial)
      for (const auto& [name, ms] : timer.results()) passMs[name] += ms;
    record();
    VK_CHECK(vkEndCommandBuffer(cmd));
    VkCommandBufferSubmitInfo si{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    si.commandBuffer = cmd;
    VkSubmitInfo2 sub{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    sub.commandBufferInfoCount = 1;
    sub.pCommandBufferInfos = &si;
    VK_CHECK(vkQueueSubmit2(ctx.queue, 1, &sub, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
  };

  // P1
  submit([&] {
    // New images, nothing earlier to wait for; their (undefined) contents are cleared.
    for (const Image* img : {&pos, &nrm})
      imageBarrier(cmd, img->image, VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    timer.begin(cmd, "P1 uv raster");
    VkRenderingAttachmentInfo att[2]{};
    const Image* targets[2] = {&pos, &nrm};
    for (int i = 0; i < 2; ++i) {
      att[i] = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
      att[i].imageView = targets[i]->view;
      att[i].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      att[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;  // 0 => posTex.w = 0 = not covered
      att[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    }
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, extent};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 2;
    ri.pColorAttachments = att;
    vkCmdBeginRendering(cmd, &ri);
    VkViewport viewport{0, 0, static_cast<float>(extent.width), static_cast<float>(extent.height), 0, 1};
    VkRect2D scissor{{0, 0}, extent};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p1);
    const VkBuffer vbs[2] = {mesh.vertex.buffer, mesh.uv.buffer};
    const VkDeviceSize offsets[2] = {0, 0};
    vkCmdBindVertexBuffers(cmd, 0, 2, vbs, offsets);
    vkCmdBindIndexBuffer(cmd, mesh.index.buffer, 0, VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexed(cmd, mesh.indexCount, 1, 0, 0, 0);
    vkCmdEndRendering(cmd);
    timer.end(cmd);
    // P1 -> P2/P3 (RAW): the colour writes must be visible to the compute shaders' sampled reads.
    for (const Image* img : targets)
      imageBarrier(cmd, img->image, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                   VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    // The SH textures go to GENERAL for storage writes. P2 writes every texel, so UNDEFINED is fine.
    for (const Image& img : sh)
      imageBarrier(cmd, img.image, VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
  });

  // P2 in chunks of rows: about 2^23 network evaluations each (~0.1 s on the RTX 3070, well under
  // the 2 s Windows GPU timeout on the slower AMD 860M too). Rows are a multiple of 16, the group size.
  const uint32_t rows = std::max(16u, (1u << 23) / (opt.dirs * opt.atlas) / 16u * 16u);
  // P3 fills the padding between charts: ATLAS_PADDING texels at the layout resolution, scaled.
  const uint32_t radius = std::max(2u, ATLAS_PADDING * opt.atlas / ATLAS_LAYOUT_RESOLUTION);
  BakePush push{0, opt.dirs, opt.degree, radius};
  const VkDescriptorSet sets[2] = {set, net.set};
  for (uint32_t y = 0; y < opt.atlas; y += rows) {
    push.rowOffset = y;
    submit([&] {
      // Earlier chunks wrote other rows of the same images. A write after a write needs a
      // dependency, and the validation layer cannot see that the rows differ.
      memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
      timer.begin(cmd, "P2 field + SH fit");
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p2);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, computeLayout, 0, 2, sets, 0, nullptr);
      vkCmdPushConstants(cmd, computeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
      vkCmdDispatch(cmd, (opt.atlas + 15) / 16, rows / 16, 1);
      timer.end(cmd);
    });
  }

  // P3
  submit([&] {
    // P2 -> P3: P3 reads texels P2 wrote (RAW) and overwrites others P2 wrote (WAW).
    memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    timer.begin(cmd, "P3 dilation");
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p3);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, computeLayout, 0, 2, sets, 0, nullptr);
    vkCmdPushConstants(cmd, computeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, (opt.atlas + 7) / 8, (opt.atlas + 7) / 8, 1);
    timer.end(cmd);
    // P3 -> readback copies (RAW on the SH textures). posTex/nrmTex were only read since P1, so
    // that is a write-after-read: an execution dependency, no memory to make visible.
    for (const Image& img : sh)
      imageBarrier(cmd, img.image, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                   VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
                   VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL,
                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    for (const Image* img : {&pos, &nrm})
      imageBarrier(cmd, img->image, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_NONE,
                   VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
  });

  // Readback, one image at a time through one host-visible buffer.
  const uint32_t header[4] = {BAKE_MAGIC, opt.atlas, opt.degree, opt.dirs};
  out.write(reinterpret_cast<const char*>(header), sizeof(header));
  const VkDeviceSize texels = static_cast<VkDeviceSize>(opt.atlas) * opt.atlas;
  Buffer readback = createReadbackBuffer(ctx, texels * 16);
  const Image* order[SH_TEXTURES + 2] = {&sh[0], &sh[1], &sh[2], &sh[3], &sh[4], &sh[5], &sh[6], &pos, &nrm};
  uint64_t baked = 0, dilated = 0;
  for (uint32_t i = 0; i < SH_TEXTURES + 2; ++i) {
    submit([&] {
      // The previous copy wrote this buffer too (WAW; the host has finished reading it).
      memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
      VkBufferImageCopy region{};
      region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      region.imageExtent = {opt.atlas, opt.atlas, 1};
      vkCmdCopyImageToBuffer(cmd, order[i]->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                             readback.buffer, 1, &region);
      // The copy's writes must be made visible to the host read after the wait.
      memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
    });
    VK_CHECK(vmaInvalidateAllocation(ctx.allocator, readback.alloc, 0, VK_WHOLE_SIZE));
    if (i == SH_TEXTURES - 1) {  // coverage is the last float: 1.0 = 0x3C00, 0.5 = 0x3800 in fp16
      const auto* h = static_cast<const uint16_t*>(readback.mapped);
      for (VkDeviceSize t = 0; t < texels; ++t) {
        baked += h[4 * t + 3] == 0x3C00;
        dilated += h[4 * t + 3] == 0x3800;
      }
    }
    out.write(static_cast<const char*>(readback.mapped),
              static_cast<std::streamsize>(texels * (order[i]->format == POS_FORMAT ? 16 : 8)));
  }
  out.close();

  std::printf("%s\n", ctx.gpu.properties.deviceName);
  std::printf("bake %ux%u, %u directions, SH degree %u: %llu texels baked (%.1f%%), %llu filled by "
              "dilation (radius %u)\n",
              opt.atlas, opt.atlas, opt.dirs, opt.degree, static_cast<unsigned long long>(baked),
              100.0 * static_cast<double>(baked) / static_cast<double>(texels),
              static_cast<unsigned long long>(dilated), radius);
  for (const auto& [name, ms] : passMs) std::printf("%-20s %10.2f ms\n", name.c_str(), ms);
  std::printf("-> %s\n", outPath.c_str());

  destroyBuffer(ctx, readback);
  vkDestroyCommandPool(dev, cmdPool, nullptr);
  timer.destroy();
  vkDestroyPipeline(dev, p1, nullptr);
  vkDestroyPipeline(dev, p2, nullptr);
  vkDestroyPipeline(dev, p3, nullptr);
  vkDestroyPipelineLayout(dev, p1Layout, nullptr);
  vkDestroyPipelineLayout(dev, computeLayout, nullptr);
  vkDestroyDescriptorPool(dev, pool, nullptr);
  vkDestroyDescriptorSetLayout(dev, setLayout, nullptr);
  for (Image& img : sh) destroyImage(ctx, img);
  destroyImage(ctx, pos);
  destroyImage(ctx, nrm);
  destroyMesh(ctx, mesh);
  net.destroy(ctx);
  return out ? 0 : 1;
}
