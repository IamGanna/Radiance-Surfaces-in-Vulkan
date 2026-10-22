// Vulkan 1.3 skeleton: compute pass (gradient) -> blit to swapchain -> graphics pass
// (triangle) -> ImGui, with per-pass GPU timestamps.
#include "core/context.h"
#include "core/timestamps.h"

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>

#include <array>
#include <cstring>

constexpr uint32_t FRAMES_IN_FLIGHT = 2;
constexpr VkFormat GRADIENT_FORMAT = VK_FORMAT_R8G8B8A8_UNORM;

struct Frame {
  VkCommandPool pool = VK_NULL_HANDLE;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  VkSemaphore acquired = VK_NULL_HANDLE;
};

struct App {
  Context ctx;
  GpuTimer timer;
  std::array<Frame, FRAMES_IN_FLIGHT> frames;
  // Present waits on these, and an image's semaphore is only safe to reuse once that image is
  // re-acquired, so there is one per swapchain image rather than per frame in flight.
  std::vector<VkSemaphore> renderDone;

  Image gradient;
  VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
  VkDescriptorPool descPool = VK_NULL_HANDLE;
  VkDescriptorSet gradientSet = VK_NULL_HANDLE;
  VkPipelineLayout computeLayout = VK_NULL_HANDLE;
  VkPipeline computePipe = VK_NULL_HANDLE;
  VkPipelineLayout triLayout = VK_NULL_HANDLE;
  VkPipeline triPipe = VK_NULL_HANDLE;

  bool resized = false;
  uint64_t frameIndex = 0;

  VkDevice dev() const { return ctx.device.device; }

  void init() {
    ctx.init(1280, 720, "radiance_vk");
    glfwSetWindowUserPointer(ctx.window, this);
    glfwSetFramebufferSizeCallback(ctx.window, [](GLFWwindow* w, int, int) {
      static_cast<App*>(glfwGetWindowUserPointer(w))->resized = true;
    });

    for (auto& f : frames) {
      VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
      pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
      pci.queueFamilyIndex = ctx.queueFamily;
      VK_CHECK(vkCreateCommandPool(dev(), &pci, nullptr, &f.pool));
      VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
      ai.commandPool = f.pool;
      ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      ai.commandBufferCount = 1;
      VK_CHECK(vkAllocateCommandBuffers(dev(), &ai, &f.cmd));
      VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
      fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
      VK_CHECK(vkCreateFence(dev(), &fci, nullptr, &f.fence));
      VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
      VK_CHECK(vkCreateSemaphore(dev(), &sci, nullptr, &f.acquired));
    }

    const auto& qf = ctx.gpu.get_queue_families()[ctx.queueFamily];
    if (qf.timestampValidBits == 0) std::fprintf(stderr, "queue has no timestamp support\n");
    timer.init(dev(), ctx.gpu.properties.limits.timestampPeriod, qf.timestampValidBits,
               FRAMES_IN_FLIGHT);

    createPipelines();
    createSizeDependent();
    initImGui();
  }

  void createPipelines() {
    VkDescriptorSetLayoutBinding b{0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
                                   VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo lci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    lci.bindingCount = 1;
    lci.pBindings = &b;
    VK_CHECK(vkCreateDescriptorSetLayout(dev(), &lci, nullptr, &setLayout));

    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &ps;
    VK_CHECK(vkCreateDescriptorPool(dev(), &dpci, nullptr, &descPool));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = descPool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &setLayout;
    VK_CHECK(vkAllocateDescriptorSets(dev(), &dsai, &gradientSet));

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(float)};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &setLayout;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    VK_CHECK(vkCreatePipelineLayout(dev(), &plci, nullptr, &computeLayout));

    VkShaderModule comp = loadShader(dev(), SHADER_DIR "gradient.comp.spv");
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = comp;
    cpci.stage.pName = "main";
    cpci.layout = computeLayout;
    VK_CHECK(vkCreateComputePipelines(dev(), VK_NULL_HANDLE, 1, &cpci, nullptr, &computePipe));
    vkDestroyShaderModule(dev(), comp, nullptr);

    VkPipelineLayoutCreateInfo tlci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VK_CHECK(vkCreatePipelineLayout(dev(), &tlci, nullptr, &triLayout));

    VkShaderModule vert = loadShader(dev(), SHADER_DIR "triangle.vert.spv");
    VkShaderModule frag = loadShader(dev(), SHADER_DIR "triangle.frag.spv");
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vert;
    stages[0].pName = "main";
    stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = frag;
    stages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = 1;
    vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &cba;
    VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    ds.dynamicStateCount = 2;
    ds.pDynamicStates = dyn;
    VkFormat colorFormat = ctx.swapchain.image_format;
    VkPipelineRenderingCreateInfo rci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rci.colorAttachmentCount = 1;
    rci.pColorAttachmentFormats = &colorFormat;

    VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gpci.pNext = &rci;  // dynamic rendering: no VkRenderPass
    gpci.stageCount = 2;
    gpci.pStages = stages;
    gpci.pVertexInputState = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vp;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms;
    gpci.pColorBlendState = &cb;
    gpci.pDynamicState = &ds;
    gpci.layout = triLayout;
    VK_CHECK(vkCreateGraphicsPipelines(dev(), VK_NULL_HANDLE, 1, &gpci, nullptr, &triPipe));
    vkDestroyShaderModule(dev(), vert, nullptr);
    vkDestroyShaderModule(dev(), frag, nullptr);
  }

  // Everything sized by the swapchain: the gradient image, its descriptor, per-image semaphores.
  void createSizeDependent() {
    gradient = createImage2D(ctx, ctx.swapchain.extent, GRADIENT_FORMAT,
                             VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    VkDescriptorImageInfo ii{VK_NULL_HANDLE, gradient.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = gradientSet;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    w.pImageInfo = &ii;
    vkUpdateDescriptorSets(dev(), 1, &w, 0, nullptr);

    // Only grow: destroying a semaphore a past present may still reference is invalid.
    while (renderDone.size() < ctx.swapImages.size()) {
      VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
      VK_CHECK(vkCreateSemaphore(dev(), &sci, nullptr, &renderDone.emplace_back()));
    }
  }

  void recreateSwapchain() {
    int w = 0, h = 0;
    glfwGetFramebufferSize(ctx.window, &w, &h);
    while (w == 0 || h == 0) {  // minimized
      glfwWaitEvents();
      glfwGetFramebufferSize(ctx.window, &w, &h);
    }
    vkDeviceWaitIdle(dev());
    const VkFormat oldFormat = ctx.swapchain.image_format;
    ctx.createSwapchain();
    if (ctx.swapchain.image_format != oldFormat) {
      std::fprintf(stderr, "swapchain format changed; pipelines would need rebuilding\n");
      std::abort();
    }
    destroyImage(ctx, gradient);
    createSizeDependent();
    ImGui_ImplVulkan_SetMinImageCount(ctx.swapchain.image_count);
    resized = false;
  }

  void initImGui() {
    ImGui::CreateContext();
    ImGui_ImplGlfw_InitForVulkan(ctx.window, true);
    ImGui_ImplVulkan_InitInfo ii{};
    ii.ApiVersion = VK_API_VERSION_1_3;
    ii.Instance = ctx.instance.instance;
    ii.PhysicalDevice = ctx.gpu.physical_device;
    ii.Device = dev();
    ii.QueueFamily = ctx.queueFamily;
    ii.Queue = ctx.queue;
    ii.DescriptorPoolSize = IMGUI_IMPL_VULKAN_MINIMUM_IMAGE_SAMPLER_POOL_SIZE;
    ii.MinImageCount = ctx.swapchain.image_count;
    ii.ImageCount = ctx.swapchain.image_count;
    ii.UseDynamicRendering = true;
    ii.PipelineRenderingCreateInfo = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ii.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
    ii.PipelineRenderingCreateInfo.pColorAttachmentFormats = &ctx.swapchain.image_format;
    ImGui_ImplVulkan_Init(&ii);
  }

  void drawUi() {
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
    ImGui::Begin("Timings");
    ImGui::Text("%s", ctx.gpu.properties.deviceName);
    ImGui::Text("%ux%u", ctx.swapchain.extent.width, ctx.swapchain.extent.height);
    for (const auto& [name, ms] : timer.results()) ImGui::Text("%-14s %7.3f ms", name.c_str(), ms);
    if (ImGui::Checkbox("vsync", &ctx.vsync)) resized = true;  // forces swapchain rebuild
    ImGui::Text("validation messages: %u", ctx.validationMessages);
    ImGui::End();
    ImGui::Render();
  }

  void record(VkCommandBuffer cmd, uint32_t imageIndex, float time) {
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    timer.beginFrame(cmd, static_cast<uint32_t>(frameIndex % FRAMES_IN_FLIGHT));

    const VkImage swapImage = ctx.swapImages[imageIndex];
    const VkExtent2D ext = ctx.swapchain.extent;

    // --- P5 stand-in (compute): gradient into a storage image
    timer.begin(cmd, "P5 shading");
    // WAR vs. the previous frame's blit read of the same image (same queue, so the barrier's
    // first scope covers earlier submissions). UNDEFINED: old contents are overwritten anyway.
    imageBarrier(cmd, gradient.image, VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_NONE,
                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, computePipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, computeLayout, 0, 1,
                            &gradientSet, 0, nullptr);
    vkCmdPushConstants(cmd, computeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(float), &time);
    vkCmdDispatch(cmd, (ext.width + 7) / 8, (ext.height + 7) / 8, 1);
    timer.end(cmd);

    // --- P6 stand-in (graphics): copy gradient to the swapchain, triangle over it, then ImGui
    timer.begin(cmd, "P6 tonemap+ui");
    // RAW: compute writes -> blit reads.
    imageBarrier(cmd, gradient.image, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                 VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_BLIT_BIT,
                 VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL,
                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    // srcStage BLIT matches the acquire semaphore's wait stage, chaining the transition after
    // the presentation engine has released the image.
    imageBarrier(cmd, swapImage, VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_NONE,
                 VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkImageBlit region{};
    region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.srcOffsets[1] = {static_cast<int32_t>(ext.width), static_cast<int32_t>(ext.height), 1};
    region.dstSubresource = region.srcSubresource;
    region.dstOffsets[1] = region.srcOffsets[1];
    vkCmdBlitImage(cmd, gradient.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, swapImage,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region, VK_FILTER_NEAREST);
    // RAW/WAW: blit writes -> color attachment load + write.
    imageBarrier(cmd, swapImage, VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                 VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);

    VkRenderingAttachmentInfo color{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    color.imageView = ctx.swapViews[imageIndex];
    color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;  // keep the gradient
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, ext};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &color;
    vkCmdBeginRendering(cmd, &ri);
    VkViewport viewport{0, 0, static_cast<float>(ext.width), static_cast<float>(ext.height), 0, 1};
    VkRect2D scissor{{0, 0}, ext};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, triPipe);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);
    vkCmdEndRendering(cmd);
    timer.end(cmd);

    // Color writes done -> present. Visibility to the presentation engine comes from the
    // renderDone semaphore, so the destination scope is empty.
    imageBarrier(cmd, swapImage, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_NONE,
                 VK_ACCESS_2_NONE, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                 VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    VK_CHECK(vkEndCommandBuffer(cmd));
  }

  void drawFrame() {
    Frame& f = frames[frameIndex % FRAMES_IN_FLIGHT];
    VK_CHECK(vkWaitForFences(dev(), 1, &f.fence, VK_TRUE, UINT64_MAX));

    uint32_t imageIndex = 0;
    VkResult r = vkAcquireNextImageKHR(dev(), ctx.swapchain.swapchain, UINT64_MAX, f.acquired,
                                       VK_NULL_HANDLE, &imageIndex);
    if (r == VK_ERROR_OUT_OF_DATE_KHR) {
      recreateSwapchain();
      return;
    }
    if (r != VK_SUBOPTIMAL_KHR) VK_CHECK(r);
    VK_CHECK(vkResetFences(dev(), 1, &f.fence));  // only once we know we will submit

    drawUi();
    VK_CHECK(vkResetCommandBuffer(f.cmd, 0));
    record(f.cmd, imageIndex, static_cast<float>(glfwGetTime()));

    VkSemaphoreSubmitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    wait.semaphore = f.acquired;
    wait.stageMask = VK_PIPELINE_STAGE_2_BLIT_BIT;  // first swapchain access is the blit
    VkSemaphoreSubmitInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    signal.semaphore = renderDone[imageIndex];
    signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkCommandBufferSubmitInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cbi.commandBuffer = f.cmd;
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.waitSemaphoreInfoCount = 1;
    si.pWaitSemaphoreInfos = &wait;
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbi;
    si.signalSemaphoreInfoCount = 1;
    si.pSignalSemaphoreInfos = &signal;
    VK_CHECK(vkQueueSubmit2(ctx.queue, 1, &si, f.fence));

    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &renderDone[imageIndex];
    pi.swapchainCount = 1;
    pi.pSwapchains = &ctx.swapchain.swapchain;
    pi.pImageIndices = &imageIndex;
    r = vkQueuePresentKHR(ctx.queue, &pi);
    frameIndex++;
    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR || resized) {
      recreateSwapchain();
    } else {
      VK_CHECK(r);
    }
  }

  void destroy() {
    vkDeviceWaitIdle(dev());
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    timer.destroy();
    destroyImage(ctx, gradient);
    vkDestroyPipeline(dev(), triPipe, nullptr);
    vkDestroyPipelineLayout(dev(), triLayout, nullptr);
    vkDestroyPipeline(dev(), computePipe, nullptr);
    vkDestroyPipelineLayout(dev(), computeLayout, nullptr);
    vkDestroyDescriptorPool(dev(), descPool, nullptr);
    vkDestroyDescriptorSetLayout(dev(), setLayout, nullptr);
    for (VkSemaphore s : renderDone) vkDestroySemaphore(dev(), s, nullptr);
    for (auto& f : frames) {
      vkDestroySemaphore(dev(), f.acquired, nullptr);
      vkDestroyFence(dev(), f.fence, nullptr);
      vkDestroyCommandPool(dev(), f.pool, nullptr);
    }
    ctx.destroy();
  }
};

int main(int argc, char** argv) {
  // --smoke: run 400 frames, resizing the window and toggling vsync along the way, then
  // print timings and the validation message count. Used to check a build end to end.
  const bool smoke = argc > 1 && std::strcmp(argv[1], "--smoke") == 0;

  App app;
  app.init();
  while (!glfwWindowShouldClose(app.ctx.window)) {
    glfwPollEvents();
    if (smoke) {
      const uint64_t i = app.frameIndex;
      if (i == 400) break;
      if (i > 0 && i % 50 == 0) {
        const int k = static_cast<int>(i / 50);
        glfwSetWindowSize(app.ctx.window, 800 + 97 * k, 500 + 61 * k);
      }
      if (i == 200) {
        app.ctx.vsync = false;
        app.resized = true;
      }
    }
    app.drawFrame();
  }
  if (smoke) {
    for (const auto& [name, ms] : app.timer.results()) std::printf("%-14s %7.3f ms\n", name.c_str(), ms);
    std::printf("validation messages: %u\n", app.ctx.validationMessages);
  }
  const uint32_t messages = app.ctx.validationMessages;
  app.destroy();
  return smoke && messages > 0 ? 1 : 0;
}
