// Vulkan 1.3 renderer, work in progress: P4 G-buffer -> P5 shading (debug views for now) ->
// P6 present + ImGui, with per-pass GPU timestamps.
#include "core/context.h"
#include "core/mesh.h"
#include "core/timestamps.h"
#include "renderer/camera.h"
#include "renderer/gbuffer.h"
#include "renderer/shading.h"

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>

constexpr uint32_t FRAMES_IN_FLIGHT = 2;
// The render extent follows the window (the G-buffer and P5 output are recreated on resize).
// --check-silhouette pins it to 800x800 to match the dataset photos pixel for pixel; P6 then
// scales it into the window with the aspect ratio kept.
constexpr VkExtent2D DATASET_EXTENT{800, 800};
constexpr const char* MESH_PATH = "data/lego/mesh.ply";
constexpr const char* POSES_PATH = "data/nerf_synthetic/lego/transforms_test.json";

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

  MeshGpu mesh;
  GBuffer gbuf;
  Shading shade;
  Camera camera;
  TestPoses poses;
  int poseIdx = 0;
  int debugView = DEBUG_NORMAL;

  // Readback of the G-buffer position image, used by --check-silhouette.
  Buffer readback;    // G-buffer position, RGBA32F
  Buffer readbackP5;  // P5 output, RGBA8
  bool captureNext = false;

  bool resized = false;
  bool followWindow = true;  // render extent = swapchain extent
  uint64_t frameIndex = 0;
  double lastTime = 0.0;
  double lastCursorX = 0.0, lastCursorY = 0.0;
  bool dragging = false;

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

    loadScene();
    gbuf.init(ctx, ctx.swapchain.extent);
    shade.init(ctx, gbuf);
    createSizeDependent();
    initImGui();
    snapToPose(0);
    lastTime = glfwGetTime();
  }

  void loadScene() {
    MeshCpu cpu;
    std::string err;
    if (!loadPly(MESH_PATH, cpu, err)) {
      std::fprintf(stderr, "cannot load %s: %s (run from the repository root)\n", MESH_PATH,
                   err.c_str());
      std::abort();
    }
    std::printf("mesh: %zu vertices, %zu triangles, parsed in %.0f ms\n", cpu.vertices.size(),
                cpu.indices.size() / 3, cpu.stats.parseMs);
    mesh = uploadMesh(ctx, cpu);
    if (!loadTestPoses(POSES_PATH, poses, err)) {
      std::fprintf(stderr, "cannot load %s: %s\n", POSES_PATH, err.c_str());
      std::abort();
    }
    std::printf("test poses: %zu, camera_angle_x %.6f\n", poses.cameraToWorld.size(), poses.fovX);
  }

  void snapToPose(int i) {
    poseIdx = std::clamp(i, 0, static_cast<int>(poses.cameraToWorld.size()) - 1);
    camera.fovX = poses.fovX;
    camera.setFromCameraToWorld(poses.cameraToWorld[static_cast<size_t>(poseIdx)]);
  }

  // Only the per-swapchain-image semaphores depend on the swapchain now: the G-buffer and the
  // P5 output have the fixed render extent.
  void createSizeDependent() {
    // Only grow: destroying a semaphore a past present may still reference is invalid.
    while (renderDone.size() < ctx.swapImages.size()) {
      VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
      VK_CHECK(vkCreateSemaphore(dev(), &sci, nullptr, &renderDone.emplace_back()));
    }
  }

  // Recreates the G-buffer and the P5 output. The device must be idle (callers wait first).
  void setRenderExtent(VkExtent2D extent) {
    if (extent.width == gbuf.extent.width && extent.height == gbuf.extent.height) return;
    gbuf.resize(ctx, extent);
    shade.resize(ctx, gbuf);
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
    createSizeDependent();
    if (followWindow) setRenderExtent(ctx.swapchain.extent);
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

  // Free-fly: WASD move, Q/E down/up, Shift faster, hold the right mouse button to look.
  void updateCamera() {
    const double now = glfwGetTime();
    const float dt = static_cast<float>(std::min(now - lastTime, 0.1));
    lastTime = now;
    const ImGuiIO& io = ImGui::GetIO();

    double cx = 0.0, cy = 0.0;
    glfwGetCursorPos(ctx.window, &cx, &cy);
    const bool looking = !io.WantCaptureMouse &&
                         glfwGetMouseButton(ctx.window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
    if (looking && dragging) {
      constexpr float sensitivity = 0.003f;  // radians per pixel
      camera.look(-static_cast<float>(cx - lastCursorX) * sensitivity,
                  -static_cast<float>(cy - lastCursorY) * sensitivity);
    }
    dragging = looking;
    lastCursorX = cx;
    lastCursorY = cy;

    if (io.WantCaptureKeyboard) return;
    auto down = [&](int key) { return glfwGetKey(ctx.window, key) == GLFW_PRESS; };
    glm::vec3 d(0.f);
    d.x += (down(GLFW_KEY_D) ? 1.f : 0.f) - (down(GLFW_KEY_A) ? 1.f : 0.f);
    d.y += (down(GLFW_KEY_E) ? 1.f : 0.f) - (down(GLFW_KEY_Q) ? 1.f : 0.f);
    d.z += (down(GLFW_KEY_S) ? 1.f : 0.f) - (down(GLFW_KEY_W) ? 1.f : 0.f);
    if (glm::dot(d, d) > 0.f) {
      const float speed = 1.5f * (down(GLFW_KEY_LEFT_SHIFT) ? 4.f : 1.f);  // scene is ~3 units wide
      camera.move(glm::normalize(d) * speed * dt);
    }
  }

  void drawUi() {
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
    ImGui::Begin("Timings");
    ImGui::Text("%s", ctx.gpu.properties.deviceName);
    ImGui::Text("render %ux%u, window %ux%u", gbuf.extent.width, gbuf.extent.height,
                ctx.swapchain.extent.width, ctx.swapchain.extent.height);
    for (const auto& [name, ms] : timer.results()) ImGui::Text("%-14s %7.3f ms", name.c_str(), ms);
    if (ImGui::Checkbox("vsync", &ctx.vsync)) resized = true;  // forces swapchain rebuild
    ImGui::Text("validation messages: %u", ctx.validationMessages);
    ImGui::Separator();
    ImGui::Combo("debug view", &debugView, "coverage\0normal\0position\0uv\0");
    ImGui::SliderInt("test pose", &poseIdx, 0, static_cast<int>(poses.cameraToWorld.size()) - 1);
    ImGui::SameLine();
    if (ImGui::Button("snap")) snapToPose(poseIdx);
    // Horizontal field of view (the dataset's camera_angle_x is horizontal). "snap" and
    // "dataset" restore the photos' value, which is what the silhouette check relies on.
    float fovDeg = glm::degrees(camera.fovX);
    if (ImGui::SliderFloat("fov x (deg)", &fovDeg, 20.f, 120.f, "%.1f"))
      camera.fovX = glm::radians(fovDeg);
    ImGui::SameLine();
    if (ImGui::Button("dataset")) camera.fovX = poses.fovX;
    ImGui::Text("camera %.2f %.2f %.2f", camera.pos.x, camera.pos.y, camera.pos.z);
    ImGui::TextDisabled("WASD/QE move, Shift fast, right mouse look");
    ImGui::End();
    ImGui::Render();
  }

  void record(VkCommandBuffer cmd, uint32_t imageIndex) {
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    timer.beginFrame(cmd, static_cast<uint32_t>(frameIndex % FRAMES_IN_FLIGHT));

    const VkImage swapImage = ctx.swapImages[imageIndex];
    const VkExtent2D ext = ctx.swapchain.extent;
    const VkExtent2D rext = gbuf.extent;

    // --- P4 (graphics): mesh -> depth, uv, position, normal
    timer.begin(cmd, "P4 gbuffer");
    const float aspect = static_cast<float>(rext.width) / static_cast<float>(rext.height);
    gbuf.record(cmd, mesh, camera.proj(aspect) * camera.view());
    timer.end(cmd);

    // --- P5 (compute): debug view of the G-buffer into the output image
    timer.begin(cmd, "P5 shading");
    shade.record(cmd, static_cast<uint32_t>(debugView));
    timer.end(cmd);

    const bool capture = captureNext;  // --check-silhouette only
    if (capture) recordReadback(cmd);

    // --- P6 (graphics): scale the P5 output into the window, then ImGui
    timer.begin(cmd, "P6 tonemap+ui");
    // RAW: compute writes -> blit reads (and the capture copy reads, when capturing).
    imageBarrier(cmd, shade.output.image, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                 VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                 VK_PIPELINE_STAGE_2_BLIT_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
                 VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL,
                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    if (capture) recordOutputReadback(cmd);
    // srcStage ALL_TRANSFER matches the acquire semaphore's wait stage (clear and blit are both
    // transfer-class), chaining the transition after the presentation engine released the image.
    imageBarrier(cmd, swapImage, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_NONE,
                 VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    // Black bars around the aspect-preserving blit: clear the whole image first.
    const VkClearColorValue black{{0.f, 0.f, 0.f, 1.f}};
    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(cmd, swapImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &range);
    // WAW: clear -> blit write, same layout.
    imageBarrier(cmd, swapImage, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                 VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_BLIT_BIT,
                 VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

    const float scale = std::min(static_cast<float>(ext.width) / static_cast<float>(rext.width),
                                 static_cast<float>(ext.height) / static_cast<float>(rext.height));
    const int32_t dw = static_cast<int32_t>(std::lround(static_cast<float>(rext.width) * scale));
    const int32_t dh = static_cast<int32_t>(std::lround(static_cast<float>(rext.height) * scale));
    const int32_t x0 = (static_cast<int32_t>(ext.width) - dw) / 2;
    const int32_t y0 = (static_cast<int32_t>(ext.height) - dh) / 2;
    VkImageBlit region{};
    region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.srcOffsets[1] = {static_cast<int32_t>(rext.width), static_cast<int32_t>(rext.height), 1};
    region.dstSubresource = region.srcSubresource;
    region.dstOffsets[0] = {x0, y0, 0};
    region.dstOffsets[1] = {x0 + dw, y0 + dh, 1};
    vkCmdBlitImage(cmd, shade.output.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, swapImage,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region, VK_FILTER_LINEAR);
    // RAW/WAW: blit writes -> color attachment load + write (ImGui draws on top).
    imageBarrier(cmd, swapImage, VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                 VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);

    VkRenderingAttachmentInfo color{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    color.imageView = ctx.swapViews[imageIndex];
    color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;  // keep the blit
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, ext};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &color;
    vkCmdBeginRendering(cmd, &ri);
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
    captureNext = false;  // the capture was recorded into this command buffer
  }

  // Copy the G-buffer position image to the host-visible buffer. It sits in
  // SHADER_READ_ONLY_OPTIMAL after P4; P5 has read it by now, so this is WAR (no access needed
  // on the source side). The next frame's P4 re-initialises it from UNDEFINED.
  void recordReadback(VkCommandBuffer cmd) {
    imageBarrier(cmd, gbuf.position.image, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                 VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = {gbuf.extent.width, gbuf.extent.height, 1};
    vkCmdCopyImageToBuffer(cmd, gbuf.position.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           readback.buffer, 1, &copy);
    hostReadBarrier(cmd, readback.buffer);
  }

  // Copy the P5 output (already in TRANSFER_SRC_OPTIMAL for the blit) to the second buffer.
  void recordOutputReadback(VkCommandBuffer cmd) {
    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = {shade.extent.width, shade.extent.height, 1};
    vkCmdCopyImageToBuffer(cmd, shade.output.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           readbackP5.buffer, 1, &copy);
    hostReadBarrier(cmd, readbackP5.buffer);
  }

  // Make a finished copy visible to the host read that follows the fence wait.
  static void hostReadBarrier(VkCommandBuffer cmd, VkBuffer buffer) {
    VkBufferMemoryBarrier2 bb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    bb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    bb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    bb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    bb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    bb.srcQueueFamilyIndex = bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bb.buffer = buffer;
    bb.size = VK_WHOLE_SIZE;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.bufferMemoryBarrierCount = 1;
    dep.pBufferMemoryBarriers = &bb;
    vkCmdPipelineBarrier2(cmd, &dep);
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
    record(f.cmd, imageIndex);

    VkSemaphoreSubmitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    wait.semaphore = f.acquired;
    wait.stageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;  // first swapchain access is the clear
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

  // RGBA8 -> binary PPM (alpha dropped), for looking at the P5 output.
  void writePpm(const std::string& path, const uint8_t* rgba) const {
    std::ofstream out(path, std::ios::binary);
    out << "P6\n" << shade.extent.width << ' ' << shade.extent.height << "\n255\n";
    std::vector<char> rgb(static_cast<size_t>(shade.extent.width) * shade.extent.height * 3);
    for (size_t i = 0; i < rgb.size() / 3; ++i)
      for (size_t c = 0; c < 3; ++c) rgb[i * 3 + c] = static_cast<char>(rgba[i * 4 + c]);
    out.write(rgb.data(), static_cast<std::streamsize>(rgb.size()));
  }

  // --check-silhouette: render test poses, write the G-buffer coverage (position.w) as PGM files
  // and the raw position image. tools/check_silhouette.py compares them with the dataset photos.
  void checkSilhouette(const std::string& outDir) {
    std::filesystem::create_directories(outDir);
    followWindow = false;  // the photos are 800x800: render at exactly that, whatever the window is
    vkDeviceWaitIdle(dev());
    setRenderExtent(DATASET_EXTENT);
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(gbuf.extent.width) * gbuf.extent.height * 16;
    readback = createReadbackBuffer(ctx, bytes);
    readbackP5 = createReadbackBuffer(
        ctx, static_cast<VkDeviceSize>(shade.extent.width) * shade.extent.height * 4);
    for (int pose : {0, 10, 100}) {
      snapToPose(pose);
      // Every debug view of this pose, to see what P5 really produces.
      for (uint32_t view = 0; view < 4; ++view) {
        debugView = static_cast<int>(view);
        captureNext = true;
        while (captureNext) drawFrame();  // retries if the swapchain was out of date
        vkDeviceWaitIdle(dev());
        VK_CHECK(vmaInvalidateAllocation(ctx.allocator, readbackP5.alloc, 0, VK_WHOLE_SIZE));
        writePpm(outDir + "/p5_" + std::to_string(pose) + "_" + std::to_string(view) + ".ppm",
                 static_cast<const uint8_t*>(readbackP5.mapped));
      }
      VK_CHECK(vmaInvalidateAllocation(ctx.allocator, readback.alloc, 0, VK_WHOLE_SIZE));
      const float* px = static_cast<const float*>(readback.mapped);
      const size_t n = static_cast<size_t>(gbuf.extent.width) * gbuf.extent.height;
      std::vector<uint8_t> mask(n);
      size_t covered = 0;
      for (size_t i = 0; i < n; ++i) {
        mask[i] = px[i * 4 + 3] > 0.5f ? 255 : 0;
        covered += mask[i] ? 1 : 0;
      }
      const std::string path = outDir + "/sil_" + std::to_string(pose) + ".pgm";
      std::ofstream out(path, std::ios::binary);
      if (!out) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        std::abort();
      }
      out << "P5\n" << gbuf.extent.width << ' ' << gbuf.extent.height << "\n255\n";
      out.write(reinterpret_cast<const char*>(mask.data()), static_cast<std::streamsize>(n));
      out.close();
      // Raw RGBA32F position image (row-major, top row first) for the reprojection check.
      std::ofstream raw(outDir + "/pos_" + std::to_string(pose) + ".f32", std::ios::binary);
      raw.write(reinterpret_cast<const char*>(px), static_cast<std::streamsize>(bytes));
      std::printf("pose %d: coverage %.2f%% -> %s\n", pose,
                  100.0 * static_cast<double>(covered) / static_cast<double>(n), path.c_str());
    }
  }

  void destroy() {
    vkDeviceWaitIdle(dev());
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    timer.destroy();
    if (readback.buffer) destroyBuffer(ctx, readback);
    if (readbackP5.buffer) destroyBuffer(ctx, readbackP5);
    shade.destroy(ctx);
    gbuf.destroy(ctx);
    destroyMesh(ctx, mesh);
    for (VkSemaphore s : renderDone) vkDestroySemaphore(dev(), s, nullptr);
    for (auto& f : frames) {
      vkDestroySemaphore(dev(), f.acquired, nullptr);
      vkDestroyFence(dev(), f.fence, nullptr);
      vkDestroyCommandPool(dev(), f.pool, nullptr);
    }
    ctx.destroy();
  }
};

// --mesh-info [mesh.ply]: parse only (no window, no GPU) and print numbers that
// tools/check_mesh_load.py reproduces independently with NumPy.
static int meshInfo(const char* path) {
  MeshCpu mesh;
  std::string err;
  if (!loadPly(path, mesh, err)) {
    std::fprintf(stderr, "loadPly: %s\n", err.c_str());
    return 1;
  }
  const MeshStats& s = mesh.stats;
  std::printf("vertices %zu\n", mesh.vertices.size());
  std::printf("triangles %zu\n", mesh.indices.size() / 3);
  std::printf("bbox_min %.5f %.5f %.5f\n", s.bboxMin.x, s.bboxMin.y, s.bboxMin.z);
  std::printf("bbox_max %.5f %.5f %.5f\n", s.bboxMax.x, s.bboxMax.y, s.bboxMax.z);
  std::printf("normal_len %.4f %.4f zero %u\n", s.normalLenMin, s.normalLenMax, s.zeroNormals);
  std::printf("parse_ms %.0f\n", s.parseMs);
  return 0;
}

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "";
  if (mode == "--mesh-info") return meshInfo(argc > 2 ? argv[2] : MESH_PATH);

  // --smoke: run 400 frames, resizing the window, toggling vsync and snapping to test poses
  // along the way, then print timings and the validation message count. Used to check a build
  // end to end.
  const bool smoke = mode == "--smoke";
  const bool silhouette = mode == "--check-silhouette";

  App app;
  app.init();
  if (silhouette) {
    app.checkSilhouette(argc > 2 ? argv[2] : "silhouette_out");
    const uint32_t messages = app.ctx.validationMessages;
    std::printf("validation messages: %u\n", messages);
    app.destroy();
    return messages > 0 ? 1 : 0;
  }

  while (!glfwWindowShouldClose(app.ctx.window)) {
    glfwPollEvents();
    if (smoke) {
      const uint64_t i = app.frameIndex;
      if (i == 400) break;
      if (i > 0 && i % 50 == 0) {
        const int k = static_cast<int>(i / 50);
        glfwSetWindowSize(app.ctx.window, 800 + 97 * k, 500 + 61 * k);
        app.snapToPose(k * 37);
        app.camera.fovX = glm::radians(40.f + 10.f * static_cast<float>(k));  // exercise the fov slider's range
        app.debugView = k % 4;
      }
      if (i == 200) {
        app.ctx.vsync = false;
        app.resized = true;
      }
    } else {
      app.updateCamera();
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
