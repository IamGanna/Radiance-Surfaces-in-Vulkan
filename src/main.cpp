// Vulkan 1.3 renderer, work in progress: P4 G-buffer -> P5 shading (debug views for now) ->
// P6 tonemap + ImGui, with per-pass GPU timestamps.
#include "baker/baker.h"
#include "baker/uv_atlas.h"
#include "core/context.h"
#include "core/fps_stats.h"
#include "core/mesh.h"
#include "core/results.h"
#include "network/network_test.h"
#include "core/timestamps.h"
#include "renderer/camera.h"
#include "renderer/gbuffer.h"
#include "renderer/shading.h"
#include "renderer/tonemap.h"

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>
#include <stb_image_write.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <chrono>
#include <thread>

constexpr uint32_t FRAMES_IN_FLIGHT = 2;
// Render extents. By default the render extent follows the window (the G-buffer and the P5
// output are recreated on resize). The ImGui "render size" can pin it: 800x800 matches the
// dataset photos pixel for pixel, 1920x1080 is the size timings are reported at. P6 scales the
// result into the window with the aspect ratio kept.
constexpr VkExtent2D DATASET_EXTENT{800, 800};
constexpr VkExtent2D TIMING_EXTENT{1920, 1080};
constexpr const char* MESH_PATH = "data/lego/mesh.ply";
constexpr const char* NETWORK_PATH = "data/lego/network.json";  // tools/export_weights.py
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
  Tonemap tone;
  Network network;  // path B's weights; stays empty if data/lego/network.json is missing
  Camera camera;
  TestPoses poses;
  int poseIdx = 0;

  // UI state
  int path = PATH_DEBUG;  // A needs the atlas mesh and a bake (app --bake), B needs data/lego/network.json
  int shDegree = 2;       // 0 (diffuse only), 1, 2: path A only; below the bake's degree = truncated
  std::string bakeFile = bakePath(4096, 2, 64);  // path A's SH textures (--atlas, --sh-degree, --dirs)
  bool atlasMesh = false;                    // the mesh has atlas UVs (data/lego/atlas.bin)
  int debugView = DEBUG_NORMAL;
  float exposure = 0.f;  // EV
  int tonemapMode = TONEMAP_CLAMP;
  int renderSizeMode = 0;         // 0 window, 1 dataset 800x800, 2 timing 1920x1080
  int appliedRenderSizeMode = 0;  // the mode the current render extent was made for
  // Anti-aliasing by supersampling: P4 and P5 run at `ssaa` times the output size in each axis and
  // P6 averages each ssaa x ssaa block in linear light, before exposure and tonemap. Only 1 (off)
  // and 2: at exactly 2x, P6's one bilinear tap per output pixel lands on the corner the four
  // samples share, so the sampler weights them 1/4 each (an exact box filter, no shader change).
  uint32_t ssaa = 1;
  uint32_t appliedSsaa = 1;  // the factor the current render extent was made for
  VkExtent2D outExtent{};    // what P6 writes (window area, capture image); render = ssaa x this

  // Evaluation captures (--check-silhouette, --check-tonemap): the P6 pass is repeated into an
  // offscreen 8-bit image, so what is read back is exactly what the shader displays.
  Image captureImg;
  Buffer readback;     // G-buffer position, RGBA32F (silhouette check only)
  Buffer readbackOut;  // P6 result, RGBA8
  bool captureNext = false;

  FpsStats fps;            // CPU frame times for the FPS readout and graph
  std::vector<float> fpsPlot;  // the graph's values, rebuilt every frame
  bool fpsPaused = false;  // freeze the numbers and the graph to read them
  int fpsSettings = -1;    // path, render size, AA and vsync the samples were taken with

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
    outExtent = ctx.swapchain.extent;  // ssaa starts at 1
    shade.init(ctx, gbuf);
    if (std::filesystem::exists(NETWORK_PATH)) {
      try {
        network.load(ctx, NETWORK_PATH);
        shade.initPathB(ctx, network);
      } catch (const std::exception& e) {
        std::fprintf(stderr, "path B unavailable: %s\n", e.what());
      }
    } else {
      std::printf("%s not found: path B is off (python tools/export_weights.py data/lego/model.ingp)\n",
                  NETWORK_PATH);
    }
    // The bake's texels belong to the atlas mesh's UVs: without that mesh path A would be garbage.
    std::string err;
    if (!atlasMesh)
      std::printf("%s not found: path A is off (app --bake)\n", ATLAS_MESH_PATH);
    else if (!shade.initPathA(ctx, bakeFile, err))
      std::printf("path A is off: %s\n", err.c_str());
    tone.init(ctx, ctx.swapchain.image_format);
    tone.setSource(ctx, shade.output.view);
    createSizeDependent();
    initImGui();
    snapToPose(0);
    lastTime = glfwGetTime();
  }

  void loadScene() {
    // The atlas mesh (made by --bake) has the UVs path A needs; both paths then draw the same mesh.
    // Without it, the 512 export without UVs (paths B and debug only).
    atlasMesh = std::filesystem::exists(ATLAS_MESH_PATH);
    const char* meshPath = atlasMesh ? ATLAS_MESH_PATH : MESH_PATH;
    MeshCpu cpu;
    std::string err;
    if (!(atlasMesh ? loadMeshBin(meshPath, cpu, err) : loadPly(meshPath, cpu, err))) {
      std::fprintf(stderr, "cannot load %s: %s (run from the repository root)\n", meshPath,
                   err.c_str());
      std::abort();
    }
    std::printf("mesh %s: %zu vertices, %zu triangles, loaded in %.0f ms\n", meshPath,
                cpu.vertices.size(), cpu.indices.size() / 3, cpu.stats.parseMs);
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

  // Only the per-swapchain-image semaphores depend on the swapchain: the G-buffer and the P5
  // output have their own render extent.
  void createSizeDependent() {
    // Only grow: destroying a semaphore a past present may still reference is invalid.
    while (renderDone.size() < ctx.swapImages.size()) {
      VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
      VK_CHECK(vkCreateSemaphore(dev(), &sci, nullptr, &renderDone.emplace_back()));
    }
  }

  // Recreates the G-buffer and the P5 output and re-points P6 at the new HDR image. The device
  // must be idle (callers wait first).
  void setRenderExtent(VkExtent2D extent) {
    if (extent.width == gbuf.extent.width && extent.height == gbuf.extent.height) return;
    gbuf.resize(ctx, extent);
    shade.resize(ctx, gbuf);
    tone.setSource(ctx, shade.output.view);
  }

  // Sets the size P6 produces; P4 and P5 render at ssaa times it. The device must be idle.
  void setOutputExtent(VkExtent2D extent) {
    outExtent = extent;
    setRenderExtent({extent.width * ssaa, extent.height * ssaa});
    appliedSsaa = ssaa;
  }

  // Applies the "render size" and "anti-aliasing" choices. Runs at the start of a frame, never
  // mid-recording.
  void applyRenderSize() {
    vkDeviceWaitIdle(dev());
    followWindow = renderSizeMode == 0;
    const VkExtent2D target = renderSizeMode == 0   ? ctx.swapchain.extent
                              : renderSizeMode == 1 ? DATASET_EXTENT
                                                    : TIMING_EXTENT;
    setOutputExtent(target);
    appliedRenderSizeMode = renderSizeMode;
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
    if (followWindow) setOutputExtent(ctx.swapchain.extent);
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

  P5Params p5Params() const {
    P5Params p;
    p.camPos = glm::vec4(camera.pos, 1.f);
    p.path = static_cast<uint32_t>(path);
    p.shDegree = static_cast<uint32_t>(shDegree);
    p.debugView = static_cast<uint32_t>(debugView);
    return p;
  }

  // Radiance (path A/B and the HDR ramp) goes through exposure, tonemap and sRGB. The other
  // debug views are data already mapped to colours: they skip the transfer function, otherwise
  // they would look washed out.
  TonemapParams tonemapParams() const {
    TonemapParams t;
    t.exposure = exposure;
    t.mode = static_cast<uint32_t>(tonemapMode);
    t.encode = (path != PATH_DEBUG || debugView == DEBUG_RAMP) ? 1u : 0u;
    return t;
  }

  void drawUi() {
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
    ImGui::Begin("Timings");
    ImGui::Text("%s", ctx.gpu.properties.deviceName);
    ImGui::Text("render %ux%u -> %ux%u, window %ux%u", gbuf.extent.width, gbuf.extent.height,
                outExtent.width, outExtent.height, ctx.swapchain.extent.width,
                ctx.swapchain.extent.height);
    for (const auto& [name, ms] : timer.results()) ImGui::Text("%-14s %7.3f ms", name.c_str(), ms);
    if (ImGui::Checkbox("vsync", &ctx.vsync)) resized = true;  // forces swapchain rebuild
    drawFrameRate();
    ImGui::Text("validation messages: %u", ctx.validationMessages);

    ImGui::SeparatorText("shading");
    // Path A needs the atlas mesh and the baked SH textures, path B needs data/lego/network.json.
    ImGui::BeginDisabled(!shade.hasPathA());
    ImGui::RadioButton("path A (SH)", &path, PATH_A);
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(!shade.hasPathB());
    ImGui::RadioButton("path B (network)", &path, PATH_B);
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::RadioButton("debug", &path, PATH_DEBUG);
    ImGui::BeginDisabled(path != PATH_A);  // SH only exists in path A
    ImGui::Combo("SH degree", &shDegree, "0 (diffuse only)\000" "1\000" "2\000");
    ImGui::EndDisabled();
    ImGui::BeginDisabled(path != PATH_DEBUG);
    ImGui::Combo("debug view", &debugView, "coverage\000normal\000position\000uv\000hdr ramp (test)\000");
    ImGui::EndDisabled();

    ImGui::SeparatorText("display (P6)");
    const bool encode = tonemapParams().encode != 0;
    ImGui::BeginDisabled(!encode);  // debug data views bypass exposure, tonemap and sRGB
    ImGui::SliderFloat("exposure (EV)", &exposure, -4.f, 4.f, "%.2f");
    ImGui::Combo("tonemap", &tonemapMode, "clamp\000Reinhard\000");
    ImGui::EndDisabled();
    if (!encode) ImGui::TextDisabled("data view: no exposure, tonemap or sRGB");
    ImGui::Combo("render size", &renderSizeMode,
                 "window\000" "800x800 (dataset)\000" "1920x1080 (timing)\000");
    int aa = ssaa == 2 ? 1 : 0;  // applied by drawFrame at the start of the next frame
    if (ImGui::Combo("anti-aliasing", &aa, "off\000" "2x2 supersampling\000")) ssaa = aa ? 2u : 1u;

    ImGui::SeparatorText("camera");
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

  // FPS avg / min / max / 1% low over the last 5 s and since the last reset, and a graph of
  // the last 5 s of frame times with the targets (8 ms path A, 16.6 ms path B) drawn across.
  // Everything restarts when the path, render size, anti-aliasing or vsync changes, so two
  // settings never mix.
  void drawFrameRate() {
    const int settings = path | renderSizeMode << 4 | static_cast<int>(ssaa) << 8 |
                         (ctx.vsync ? 1 << 12 : 0);
    if (settings != fpsSettings) {
      fps.reset();
      fpsSettings = settings;
    }
    if (fpsPaused)
      fps.stopClock();
    else
      fps.add(glfwGetTime());
    const FpsStats::Summary& recent = fps.recent();
    const FpsStats::Summary& total = fps.sinceReset();

    ImGui::SeparatorText("frame rate (CPU, whole frame)");
    if (ImGui::BeginTable("fps", 5, ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_BordersInnerV)) {
      for (const char* h : {"FPS", "avg", "min", "max", "1% low"})
        ImGui::TableSetupColumn(h);
      ImGui::TableHeadersRow();
      auto row = [](const char* label, const FpsStats::Summary& s) {
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::TextUnformatted(label);
        for (double v : {s.avgFps, s.minFps, s.maxFps, s.low1Fps}) {
          ImGui::TableNextColumn();
          ImGui::Text("%6.1f", v);
        }
      };
      row("last 5 s", recent);
      row("since reset", total);
      ImGui::EndTable();
    }
    ImGui::TextDisabled("avg ms: %.2f (5 s) / %.2f (reset)", recent.avgMs, total.avgMs);
    const double warmup = fps.warmupLeft();
    if (warmup > 0.0) {
      ImGui::TextDisabled("since reset: starts in %.1f s (skips the first %.1f s)", warmup,
                          FpsStats::WARMUP_S);
    } else {
      const int secs = static_cast<int>(total.seconds);
      ImGui::TextDisabled("since reset: %zu frames, %d:%02d", total.frames, secs / 60, secs % 60);
    }

    // Scale to the slowest frame shown, rounded up to 5 ms, and at least 20 ms so both target
    // lines stay in view when the frame rate is high.
    const ImVec2 size(std::max(ImGui::GetContentRegionAvail().x, 300.f), 90.f);
    fps.plot(fpsPlot, static_cast<size_t>(size.x));
    const float slowest = fpsPlot.empty() ? 0.f : *std::max_element(fpsPlot.begin(), fpsPlot.end());
    const float top = std::max(20.f, std::ceil(slowest * 1.1f / 5.f) * 5.f);
    char overlay[64];
    std::snprintf(overlay, sizeof overlay, "frame time, last %.1f s", recent.seconds);
    ImGui::PlotLines("##frametime", fpsPlot.data(), static_cast<int>(fpsPlot.size()), 0, overlay,
                     0.f, top, size);
    const ImVec2 lo = ImGui::GetItemRectMin(), hi = ImGui::GetItemRectMax();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    struct Line { float ms; ImU32 color; const char* label; };
    const Line lines[] = {{8.f, IM_COL32(90, 200, 120, 220), "8 ms (A)"},
                          {16.6f, IM_COL32(230, 170, 60, 220), "16.6 ms (B)"}};
    for (const Line& l : lines) {
      const float y = hi.y - (hi.y - lo.y) * l.ms / top;
      dl->AddLine(ImVec2(lo.x, y), ImVec2(hi.x, y), l.color);
    }
    // Legend under the graph rather than labels on the lines, which the trace would cross.
    ImGui::TextDisabled("0 - %.0f ms", top);
    for (const Line& l : lines) {
      ImGui::SameLine();
      ImGui::PushStyleColor(ImGuiCol_Text, l.color);
      ImGui::Text("-- %s", l.label);
      ImGui::PopStyleColor();
    }
    ImGui::Checkbox("pause", &fpsPaused);
    ImGui::SameLine();
    if (ImGui::Button("reset")) fps.reset();
  }

  void record(VkCommandBuffer cmd, uint32_t imageIndex) {
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    timer.beginFrame(cmd, static_cast<uint32_t>(frameIndex % FRAMES_IN_FLIGHT));

    const VkImage swapImage = ctx.swapImages[imageIndex];
    const VkExtent2D ext = ctx.swapchain.extent;
    const VkExtent2D rext = gbuf.extent;
    const bool capture = captureNext;  // --check-* modes only
    const TonemapParams tp = tonemapParams();

    // --- P4 (graphics): mesh -> depth, uv, position, normal
    timer.begin(cmd, "P4 gbuffer");
    const float aspect = static_cast<float>(rext.width) / static_cast<float>(rext.height);
    gbuf.record(cmd, mesh, camera.proj(aspect) * camera.view());
    timer.end(cmd);

    // --- P5 (compute): G-buffer -> linear HDR image
    timer.begin(cmd, "P5 shading");
    shade.record(cmd, p5Params());
    timer.end(cmd);

    // P5 -> P6 (RAW): the compute shader's storage writes must be visible to P6's sampled read,
    // and the image changes from GENERAL (storage) to the layout a sampled image needs.
    imageBarrier(cmd, shade.output.image, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                 VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                 VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_GENERAL,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    if (capture && readback.buffer) recordPositionReadback(cmd);

    // --- P6 (graphics): HDR -> display colours into the window, then ImGui on top
    timer.begin(cmd, "P6 tonemap+ui");
    // The acquire semaphore waits at COLOR_ATTACHMENT_OUTPUT (the first use of the swapchain
    // image is the clear of the rendering below); srcStage matches it, chaining the transition
    // after the presentation engine has released the image. Old contents are not needed.
    imageBarrier(cmd, swapImage, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                 VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    VkRenderingAttachmentInfo color{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    color.imageView = ctx.swapViews[imageIndex];
    color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;  // black bars around the aspect-preserving image
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color.clearValue.color = {{0.f, 0.f, 0.f, 1.f}};
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, ext};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &color;
    vkCmdBeginRendering(cmd, &ri);
    tone.draw(cmd, false, fitRect(rext, ext), tp);
    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);  // sets its own viewport
    vkCmdEndRendering(cmd);
    if (capture && readbackOut.buffer) recordCaptureTarget(cmd, tp);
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

  // The same P6 pass again, into the offscreen 8-bit target at the output extent (the render
  // extent divided by ssaa), then a copy to the host-visible buffer. Used by the --check-* modes
  // and the evaluation capture.
  void recordCaptureTarget(VkCommandBuffer cmd, const TonemapParams& tp) {
    // WAR against the previous capture's copy out of this image; contents are not needed.
    imageBarrier(cmd, captureImg.image, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_NONE,
                 VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    VkRenderingAttachmentInfo color{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    color.imageView = captureImg.view;
    color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color.clearValue.color = {{0.f, 0.f, 0.f, 1.f}};
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, outExtent};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &color;
    vkCmdBeginRendering(cmd, &ri);
    tone.draw(cmd, true, VkRect2D{{0, 0}, outExtent}, tp);
    vkCmdEndRendering(cmd);
    // RAW: colour writes -> the copy's transfer read.
    imageBarrier(cmd, captureImg.image, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
                 VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = {outExtent.width, outExtent.height, 1};
    vkCmdCopyImageToBuffer(cmd, captureImg.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           readbackOut.buffer, 1, &copy);
    hostReadBarrier(cmd, readbackOut.buffer);
  }

  // Copy the G-buffer position image to the host-visible buffer. It sits in
  // SHADER_READ_ONLY_OPTIMAL after P4; P5 has read it by now, so this is WAR (no access needed
  // on the source side). The next frame's P4 re-initialises it from UNDEFINED.
  void recordPositionReadback(VkCommandBuffer cmd) {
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
    if (renderSizeMode != appliedRenderSizeMode || ssaa != appliedSsaa) applyRenderSize();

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
    wait.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;  // first swapchain use: the clear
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

  // --- evaluation checks -------------------------------------------------------------------

  // Pins the output extent to the dataset's 800x800 (the render extent to ssaa x that) and
  // creates the offscreen capture target.
  void prepareCapture(const std::string& outDir) {
    std::filesystem::create_directories(outDir);
    followWindow = false;  // the photos are 800x800: output exactly that, whatever the window is
    vkDeviceWaitIdle(dev());
    setOutputExtent(DATASET_EXTENT);
    captureImg = createImage2D(ctx, outExtent, CAPTURE_FORMAT,
                               VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    readbackOut = createReadbackBuffer(
        ctx, static_cast<VkDeviceSize>(outExtent.width) * outExtent.height * 4);
  }

  // Renders one frame with a capture and returns the P6 result (RGBA8, row 0 = top).
  const uint8_t* captureFrame() {
    captureNext = true;
    while (captureNext) drawFrame();  // retries if the swapchain was out of date
    vkDeviceWaitIdle(dev());
    VK_CHECK(vmaInvalidateAllocation(ctx.allocator, readbackOut.alloc, 0, VK_WHOLE_SIZE));
    return static_cast<const uint8_t*>(readbackOut.mapped);
  }

  // RGBA8 -> binary PPM (alpha dropped), for looking at what P6 produced.
  void writePpm(const std::string& file, const uint8_t* rgba) const {
    std::ofstream out(file, std::ios::binary);
    out << "P6\n" << outExtent.width << ' ' << outExtent.height << "\n255\n";
    std::vector<char> rgb(static_cast<size_t>(outExtent.width) * outExtent.height * 3);
    for (size_t i = 0; i < rgb.size() / 3; ++i)
      for (size_t c = 0; c < 3; ++c) rgb[i * 3 + c] = static_cast<char>(rgba[i * 4 + c]);
    out.write(rgb.data(), static_cast<std::streamsize>(rgb.size()));
  }

  // --check-silhouette: render test poses, write the G-buffer coverage (position.w) as PGM files
  // and the raw position image. tools/check_silhouette.py compares them with the dataset photos.
  void checkSilhouette(const std::string& outDir) {
    prepareCapture(outDir);
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(gbuf.extent.width) * gbuf.extent.height * 16;
    readback = createReadbackBuffer(ctx, bytes);
    path = PATH_DEBUG;
    for (int pose : {0, 10, 100}) {
      snapToPose(pose);
      // Every data debug view of this pose, to see what P5 + P6 really produce.
      for (uint32_t view = 0; view < 4; ++view) {
        debugView = static_cast<int>(view);
        const uint8_t* rgba = captureFrame();
        writePpm(outDir + "/p6_" + std::to_string(pose) + "_" + std::to_string(view) + ".ppm", rgba);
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
      const std::string maskPath = outDir + "/sil_" + std::to_string(pose) + ".pgm";
      std::ofstream out(maskPath, std::ios::binary);
      if (!out) {
        std::fprintf(stderr, "cannot write %s\n", maskPath.c_str());
        std::abort();
      }
      out << "P5\n" << gbuf.extent.width << ' ' << gbuf.extent.height << "\n255\n";
      out.write(reinterpret_cast<const char*>(mask.data()), static_cast<std::streamsize>(n));
      out.close();
      // Raw RGBA32F position image (row-major, top row first) for the reprojection check.
      std::ofstream raw(outDir + "/pos_" + std::to_string(pose) + ".f32", std::ios::binary);
      raw.write(reinterpret_cast<const char*>(px), static_cast<std::streamsize>(bytes));
      std::printf("pose %d: coverage %.2f%% -> %s\n", pose,
                  100.0 * static_cast<double>(covered) / static_cast<double>(n), maskPath.c_str());
    }
  }

  // --check-tonemap: render the known HDR ramp (P5 debug view 4) through P6 with a few
  // exposure / tonemap settings and write the 8-bit result. tools/check_tonemap.py recomputes
  // it in NumPy. The case table must match the one in that script.
  void checkTonemap(const std::string& outDir) {
    prepareCapture(outDir);
    snapToPose(0);
    path = PATH_DEBUG;
    debugView = DEBUG_RAMP;
    struct Case {
      float ev;
      int mode;
    };
    const Case cases[] = {{0.f, TONEMAP_CLAMP}, {0.f, TONEMAP_REINHARD}, {1.f, TONEMAP_CLAMP},
                          {-1.f, TONEMAP_REINHARD}};
    for (size_t k = 0; k < std::size(cases); ++k) {
      exposure = cases[k].ev;
      tonemapMode = cases[k].mode;
      const uint8_t* rgba = captureFrame();
      const std::string file = outDir + "/tone_" + std::to_string(k) + ".rgba";
      std::ofstream out(file, std::ios::binary);
      out.write(reinterpret_cast<const char*>(rgba),
                static_cast<std::streamsize>(outExtent.width) * outExtent.height * 4);
      std::printf("case %zu: exposure %+.1f EV, tonemap %s -> %s\n", k, cases[k].ev,
                  cases[k].mode == TONEMAP_CLAMP ? "clamp" : "reinhard", file.c_str());
    }
  }

  // --- results for the evaluation (#38, #40, #45) ---------------------------------------------

  // --capture-test-views: render every test pose of transforms_test.json at 800x800 through the
  // real P6 pass and write out_dir/r_<i>.png (the dataset's own file names, so eval/ can pair them
  // with data/nerf_synthetic/lego/test/r_<i>.png), plus capture_info.json with GPU + driver.
  // The background is black (P5 writes coverage 0 there); an evaluation has to composite the photo
  // the same way.
  void captureTestViews(const std::string& outDir, const char* pathName) {
    prepareCapture(outDir);
    const uint32_t w = outExtent.width, h = outExtent.height;
    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    const int count = static_cast<int>(poses.cameraToWorld.size());
    for (int i = 0; i < count; ++i) {
      snapToPose(i);
      const uint8_t* rgba = captureFrame();
      for (size_t k = 0; k < static_cast<size_t>(w) * h; ++k)
        for (size_t c = 0; c < 3; ++c) rgb[k * 3 + c] = rgba[k * 4 + c];
      const std::string file = outDir + "/r_" + std::to_string(i) + ".png";
      if (!stbi_write_png(file.c_str(), static_cast<int>(w), static_cast<int>(h), 3, rgb.data(),
                          static_cast<int>(w * 3))) {
        std::fprintf(stderr, "cannot write %s\n", file.c_str());
        std::abort();
      }
      if ((i + 1) % 50 == 0 || i + 1 == count) std::printf("captured %d / %d\n", i + 1, count);
    }
    nlohmann::json info = {{"schema", 1},
                           {"scene", "lego"},
                           {"path", pathName},
                           {"bake", path == PATH_A ? bakeFile : ""},
                           {"sh_degree", shDegree},
                           {"debug_view", debugView},
                           {"images", count},
                           {"file_pattern", "r_<i>.png"},
                           {"size", {w, h}},
                           {"ssaa", ssaa},
                           {"render_extent", {gbuf.extent.width, gbuf.extent.height}},
                           {"channels", "RGB, 8 bit; background black"},
                           {"poses", POSES_PATH},
                           {"exposure_ev", exposure},
                           {"tonemap", tonemapMode == TONEMAP_CLAMP ? "clamp" : "reinhard"},
                           {"srgb_encoded", tonemapParams().encode != 0},
                           {"gpu", toJson(queryGpuInfo(ctx))}};
    std::ofstream(outDir + "/capture_info.json") << info.dump(2) << "\n";
  }

  // Options of --benchmark besides the output file.
  struct BenchOptions {
    int frames = 1000;      // timed frames on the fixed pose
    int warmup = 100;       // frames thrown away before them
    int poseCycles = 5;     // passes over all test poses for the second block (0 = skip it)
    int pose = 0;           // the fixed pose
    double coolToC = 70.0;  // wait for the GPU to be this cool before each block (0 = do not wait)
    int coolTimeoutS = 300;
    VkExtent2D extent{};
  };

  // Per-pass GPU times of one block of frames.
  struct Samples {
    std::vector<std::string> order;
    std::map<std::string, std::vector<double>> pass;
    std::vector<double> total, wall;
  };

  // Draws `count` frames and collects one measurement per frame that yields new timestamps.
  // `poseOf(i)` is the test pose of frame i; the first `skip` frames are not collected.
  template <class PoseFn>
  Samples measure(int count, int skip, PoseFn poseOf) {
    Samples s;
    uint64_t lastSerial = timer.resultsSerial();
    double t0 = glfwGetTime();
    for (int i = 0; i < count + skip; ++i) {
      glfwPollEvents();
      snapToPose(poseOf(i));
      drawFrame();
      const double t1 = glfwGetTime();
      if (timer.resultsSerial() != lastSerial) {  // a new set of per-pass times is available
        lastSerial = timer.resultsSerial();
        if (i >= skip) {
          double sum = 0.0;
          for (const auto& [name, ms] : timer.results()) {
            if (!s.pass.count(name)) s.order.push_back(name);
            s.pass[name].push_back(ms);
            sum += ms;
          }
          s.total.push_back(sum);
        }
      }
      if (i >= skip) s.wall.push_back((t1 - t0) * 1e3);
      t0 = t1;
    }
    vkDeviceWaitIdle(dev());
    return s;
  }

  static nlohmann::json statsJson(const Samples& s) {
    nlohmann::json passes = nlohmann::json::object();
    for (const auto& name : s.order) passes[name] = toJson(computeStats(s.pass.at(name)));
    return {{"passes", passes},
            {"gpu_total", toJson(computeStats(s.total))},
            {"frame_wall_ms", toJson(computeStats(s.wall))}};
  }

  // A laptop GPU at 90 C can run at a tenth of its clock, and then no timing means anything.
  // Waits (window events keep being handled) until the temperature is at most `maxC`; where the
  // temperature cannot be read (not an NVIDIA GPU, no nvidia-smi) it does nothing.
  void waitForCool(double maxC, int timeoutS) {
    if (maxC <= 0.0) return;
    const double start = glfwGetTime();
    while (true) {
      const auto state = queryGpuState(ctx.gpu.properties.vendorID);
      if (state.is_null() || !state["temperature_c"].is_number() || state["temperature_c"] <= maxC) return;
      if (glfwGetTime() - start > timeoutS) {
        std::fprintf(stderr, "warning: GPU still at %.0f C (wanted <= %.0f) after %d s, timing anyway\n",
                     state["temperature_c"].get<double>(), maxC, timeoutS);
        return;
      }
      glfwPollEvents();
      std::this_thread::sleep_for(std::chrono::seconds(2));
    }
  }

  // --benchmark: warm-up, then `frames` GPU timings per pass on a fixed test pose
  // (vkCmdWriteTimestamp2, one measurement per recorded frame), then `poseCycles` passes over all
  // test poses (the cost averaged over views, what the INGP-RFL baseline's `all_poses` measures).
  // Summarised into a JSON file with vsync off, with the GPU's clock and temperature around each
  // block. Meant for Release builds: a Debug run says so in the file and on stderr.
  void benchmark(const std::string& jsonPath, const BenchOptions& opt, const char* pathName) {
    ctx.vsync = false;  // timings are reported with vsync off
    resized = true;     // makes drawFrame rebuild the swapchain with the new present mode
    followWindow = false;
    vkDeviceWaitIdle(dev());
    setOutputExtent(opt.extent);  // P4 / P5 run at ssaa x this
    appliedRenderSizeMode = renderSizeMode;  // the size is already applied: keep drawFrame from redoing it

    const uint32_t vendor = ctx.gpu.properties.vendorID;
    const int nPoses = static_cast<int>(poses.cameraToWorld.size());
    snapToPose(opt.pose);
    const int fixedPose = poseIdx;  // after clamping to the available poses

    waitForCool(opt.coolToC, opt.coolTimeoutS);
    measure(opt.warmup, 0, [&](int) { return fixedPose; });  // swapchain rebuild, clocks ramping up
    nlohmann::json state = nlohmann::json::object();
    GpuSampler sampler;
    sampler.start(vendor);  // clock / temperature while the block runs, not after it
    const Samples fixed = measure(opt.frames, 0, [&](int) { return fixedPose; });
    state["fixed_pose"] = sampler.stop();

    Samples all;
    if (opt.poseCycles > 0) {
      waitForCool(opt.coolToC, opt.coolTimeoutS);
      sampler.start(vendor);
      all = measure(opt.poseCycles * nPoses, 0, [&](int i) { return i % nPoses; });
      state["all_poses"] = sampler.stop();
    }

    const GpuInfo gpu = queryGpuInfo(ctx);
    if (gpu.build != "Release")
      std::fprintf(stderr, "WARNING: %s build, validation layers on: do not report these numbers\n",
                   gpu.build.c_str());
    const char* modes[] = {"IMMEDIATE", "MAILBOX", "FIFO", "FIFO_RELAXED"};
    const VkPresentModeKHR pm = ctx.swapchain.present_mode;
    nlohmann::json out = {
        {"schema", 1},
        {"scene", "lego"},
        {"path", pathName},
        {"bake", path == PATH_A ? bakeFile : ""},
        {"sh_degree", shDegree},
        {"mesh", atlasMesh ? ATLAS_MESH_PATH : MESH_PATH},
        {"debug_view", debugView},
        {"render_extent", {gbuf.extent.width, gbuf.extent.height}},  // what P4 / P5 process
        {"output_extent", {outExtent.width, outExtent.height}},      // = render_extent / ssaa
        {"ssaa", ssaa},
        {"window_extent", {ctx.swapchain.extent.width, ctx.swapchain.extent.height}},
        {"vsync", false},
        {"present_mode", pm < 4 ? modes[pm] : "other"},
        {"pose", fixedPose},
        {"frames", opt.frames},
        {"warmup_frames", opt.warmup},
        {"gpu", toJson(gpu)},
        {"gpu_state", state},
        {"cool_to_c", opt.coolToC},
        {"notes", "pass times are GPU timestamps; P6 includes the ImGui overlay; gpu_total is the "
                  "sum of the passes, frame_wall_ms is CPU time between two frames. `passes` etc. "
                  "= fixed pose, `all_poses` = frames cycling over every test pose. gpu_state: "
                  "summary of the SM clock, temperature and throttle reasons sampled once a second "
                  "during each block (NVIDIA GPUs only, null otherwise)."}};
    out.update(statsJson(fixed));  // "passes", "gpu_total", "frame_wall_ms" of the fixed pose
    if (opt.poseCycles > 0) {
      out["all_poses"] = statsJson(all);
      out["all_poses"]["cycles"] = opt.poseCycles;
      out["all_poses"]["poses"] = nPoses;
    }
    std::ofstream(jsonPath) << out.dump(2) << "\n";

    std::printf("%s: %s, render %ux%u (ssaa %u), fixed pose %d (%zu measurements)\n", jsonPath.c_str(),
                gpu.name.c_str(), gbuf.extent.width, gbuf.extent.height, ssaa, fixedPose,
                fixed.total.size());
    auto print = [](const char* title, const Samples& s) {
      for (const auto& name : s.order) {
        const SampleStats st = computeStats(s.pass.at(name));
        std::printf("  %-8s %-14s mean %7.3f  median %7.3f  p95 %7.3f ms\n", title, name.c_str(),
                    st.mean, st.median, st.p95);
      }
    };
    print("fixed", fixed);
    if (opt.poseCycles > 0) print("all", all);
    for (const auto& [key, s] : state.items()) {
      if (s.is_null()) continue;
      std::printf("  GPU during %-10s SM clock %.0f-%.0f MHz (median %.0f, max %.0f), up to %.0f C, "
                  "throttle %s, %zu samples\n",
                  key.c_str(), s["sm_clock_mhz"]["min"].get<double>(), s["sm_clock_mhz"]["max"].get<double>(),
                  s["sm_clock_mhz"]["median"].get<double>(), s["sm_clock_max_mhz"].get<double>(),
                  s["temperature_c"]["max"].get<double>(), s["throttle_reasons_seen"].get<std::string>().c_str(),
                  s["samples"].get<size_t>());
    }
  }

  void destroy() {
    vkDeviceWaitIdle(dev());
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    timer.destroy();
    if (readback.buffer) destroyBuffer(ctx, readback);
    if (readbackOut.buffer) destroyBuffer(ctx, readbackOut);
    if (captureImg.image) destroyImage(ctx, captureImg);
    tone.destroy(ctx);
    shade.destroy(ctx);
    network.destroy(ctx);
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

// Value of "--name value" anywhere after the mode, or `def`.
static std::string option(int argc, char** argv, const char* name, const char* def) {
  for (int i = 2; i + 1 < argc; ++i)
    if (std::strcmp(argv[i], name) == 0) return argv[i + 1];
  return def;
}

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "";
  if (mode == "--mesh-info") return meshInfo(argc > 2 ? argv[2] : MESH_PATH);

  // --test-network <network.json> <dir>: network.glsl on the fixture in <dir> (tools/check_network.py)
  if (mode == "--test-network") {
    if (argc < 4) {
      std::fprintf(stderr, "usage: app --test-network <network.json> <dir>\n");
      return 2;
    }
    Context ctx;
    ctx.init(64, 64, "network_test");
    const int rc = runNetworkTest(ctx, argv[2], argv[3]);
    const uint32_t messages = ctx.validationMessages;
    std::printf("validation messages: %u\n", messages);
    ctx.destroy();
    return rc != 0 || messages > 0 ? 1 : 0;
  }

  // --bake [--atlas 4096] [--dirs 64] [--degree 2]: P1-P3, writes data/lego/sh_<N>_d<D>.bin (#25-#30)
  if (mode == "--bake") {
    BakeOptions opt;
    opt.atlas = static_cast<uint32_t>(std::atoi(option(argc, argv, "--atlas", "4096").c_str()));
    opt.dirs = static_cast<uint32_t>(std::atoi(option(argc, argv, "--dirs", "64").c_str()));
    opt.degree = static_cast<uint32_t>(std::atoi(option(argc, argv, "--degree", "2").c_str()));
    // At least 16 directions so the 9 SH of degree 2 are well determined; at most 1024 so a P2
    // chunk (16 rows at least) stays short.
    if (opt.atlas < 256 || opt.atlas > 8192 || opt.atlas % 16 != 0 || opt.dirs < 16 ||
        opt.dirs > 1024 || opt.degree > 2) {
      std::fprintf(stderr, "usage: app --bake [--atlas 256..8192, multiple of 16] [--dirs 16..1024] "
                           "[--degree 0|1|2]\n");
      return 2;
    }
    Context ctx;
    ctx.init(64, 64, "bake");
    int rc = 1;
    if (opt.atlas > ctx.gpu.properties.limits.maxImageDimension2D)
      std::fprintf(stderr, "this GPU's images are at most %u texels wide\n",
                   ctx.gpu.properties.limits.maxImageDimension2D);
    else
      rc = runBake(ctx, NETWORK_PATH, opt);
    const uint32_t messages = ctx.validationMessages;
    std::printf("validation messages: %u\n", messages);
    ctx.destroy();
    return rc != 0 || messages > 0 ? 1 : 0;
  }

  // --capture-test-views <dir> [--path A|B|debug]    PNG of every test pose (#38)
  // --benchmark [timings.json] [--frames N] [--warmup N] [--render-size WxH] [--pose I]
  //                                                  per-pass GPU timings as JSON (#40)
  // Path A reads bakePath(): [--atlas 4096] [--sh-degree 2] [--dirs 64] pick the bake (ablations).
  // Both take [--ssaa 1|2]: 2 renders P4 / P5 at twice the size per axis, P6 averages 2x2.
  // Argument errors are reported before the window and the mesh are loaded.
  const bool capture = mode == "--capture-test-views";
  const bool bench = mode == "--benchmark";
  const std::string pathArg = option(argc, argv, "--path", "debug");
  const std::string ssaaArg = option(argc, argv, "--ssaa", "1");
  if ((capture || bench) && ssaaArg != "1" && ssaaArg != "2") {
    std::fprintf(stderr, "--ssaa must be 1 or 2\n");
    return 2;
  }
  const int atlasArg = std::atoi(option(argc, argv, "--atlas", "4096").c_str());
  const int degreeArg = std::atoi(option(argc, argv, "--sh-degree", "2").c_str());
  const int dirsArg = std::atoi(option(argc, argv, "--dirs", "64").c_str());
  if (atlasArg <= 0 || degreeArg < 0 || degreeArg > 2 || dirsArg <= 0) {
    std::fprintf(stderr, "--atlas and --dirs must be > 0, --sh-degree 0, 1 or 2\n");
    return 2;
  }
  if (capture || bench) {
    if (pathArg != "debug" && pathArg != "A" && pathArg != "B") {
      std::fprintf(stderr, "--path must be A, B or debug\n");
      return 2;
    }
    if (capture && (argc < 3 || argv[2][0] == '-')) {
      std::fprintf(stderr, "usage: app --capture-test-views <out_dir> [--path A|B|debug] [--ssaa 1|2]\n");
      return 2;
    }
  }
  App::BenchOptions benchOpt;
  if (bench) {
    benchOpt.frames = std::atoi(option(argc, argv, "--frames", "1000").c_str());
    benchOpt.warmup = std::atoi(option(argc, argv, "--warmup", "100").c_str());
    benchOpt.pose = std::atoi(option(argc, argv, "--pose", "0").c_str());
    benchOpt.poseCycles = std::atoi(option(argc, argv, "--pose-cycles", "5").c_str());
    benchOpt.coolToC = std::atof(option(argc, argv, "--cool-to", "70").c_str());
    benchOpt.coolTimeoutS = std::atoi(option(argc, argv, "--cool-timeout", "300").c_str());
    const std::string size = option(argc, argv, "--render-size", "1920x1080");
    const size_t x = size.find('x');
    const unsigned long w = x == std::string::npos ? 0 : std::strtoul(size.c_str(), nullptr, 10);
    const unsigned long h = x == std::string::npos ? 0 : std::strtoul(size.c_str() + x + 1, nullptr, 10);
    if (w == 0 || h == 0 || w > 16384 || h > 16384 || benchOpt.frames < 1 || benchOpt.warmup < 0 ||
        benchOpt.poseCycles < 0 || benchOpt.coolTimeoutS < 0) {
      std::fprintf(stderr, "usage: app --benchmark [out.json] [--frames N>=1] [--warmup N>=0] "
                           "[--render-size WxH] [--pose I] [--pose-cycles N>=0] "
                           "[--cool-to C (0 = off)] [--cool-timeout S] [--ssaa 1|2]\n");
      return 2;
    }
    benchOpt.extent = {static_cast<uint32_t>(w), static_cast<uint32_t>(h)};
  }

  // --smoke: run 400 frames, resizing the window, toggling vsync and snapping to test poses
  // along the way (and cycling debug view, exposure, tonemap and render size), then print
  // timings and the validation message count. Used to check a build end to end.
  const bool smoke = mode == "--smoke";

  App app;
  app.bakeFile = bakePath(static_cast<uint32_t>(atlasArg), static_cast<uint32_t>(degreeArg),
                          static_cast<uint32_t>(dirsArg));
  app.shDegree = degreeArg;
  app.init();
  if (capture || bench) {
    app.path = PATH_DEBUG;
    if (pathArg == "A") {
      if (!app.shade.hasPathA()) {
        std::fprintf(stderr, "--path A needs %s and %s (app --bake)\n", ATLAS_MESH_PATH,
                     app.bakeFile.c_str());
        app.destroy();
        return 2;
      }
      app.path = PATH_A;
    }
    if (pathArg == "B") {
      if (!app.shade.hasPathB()) {
        std::fprintf(stderr, "--path B needs %s (python tools/export_weights.py data/lego/model.ingp)\n",
                     NETWORK_PATH);
        app.destroy();
        return 2;
      }
      app.path = PATH_B;
    }
    app.ssaa = ssaaArg == "2" ? 2u : 1u;  // applied by prepareCapture / benchmark
    if (capture) {
      app.captureTestViews(argv[2], pathArg.c_str());
    } else {
      const std::string out = argc > 2 && argv[2][0] != '-' ? argv[2] : "timings.json";
      app.benchmark(out, benchOpt, pathArg.c_str());
    }
    const uint32_t messages = app.ctx.validationMessages;
    std::printf("validation messages: %u\n", messages);
    app.destroy();
    return messages > 0 ? 1 : 0;
  }
  if (mode == "--check-silhouette" || mode == "--check-tonemap") {
    const std::string dir = argc > 2 ? argv[2] : "check_out";
    if (mode == "--check-silhouette") {
      app.checkSilhouette(dir);
    } else {
      app.checkTonemap(dir);
    }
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
        app.debugView = k % 5;
        app.exposure = static_cast<float>(k % 5) - 2.f;
        app.tonemapMode = k % 2;
        app.renderSizeMode = k % 3;
        app.ssaa = (k / 3) % 2 == 0 ? 1u : 2u;  // supersampling on for k = 3, 4, 5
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
