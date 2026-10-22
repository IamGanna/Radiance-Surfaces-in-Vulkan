# AI use log

## 2026-10-22 — Prompt 1: repo scaffold + Vulkan skeleton
- Generated (Claude Code): CMakeLists.txt (FetchContent: vk-bootstrap 1.4.357, volk SDK-1.4.357.0,
  VMA 3.3.0, GLFW 3.4, glm 1.0.1, ImGui 1.92.0; glslc build step with depfiles),
  src/core (context, VMA image helper, sync2 barrier helper, GPU timestamp helper),
  src/main.cpp (compute gradient → blit → triangle → ImGui, 2 frames in flight, resize, vsync
  toggle, `--smoke` self-test), shaders, README, .gitignore.
- Verified: one-command build is warning-free in our code; `app --smoke` (400 frames, 7 resizes,
  vsync off) reports 0 validation messages with sync validation on; loader log confirms
  VK_LAYER_KHRONOS_validation is loaded. Timings on AMD 860M at ~1480x930: P5 shading
  (gradient stand-in) 0.066 ms, P6 tonemap+ui (blit + triangle + ImGui) 0.179 ms.
- Human to verify: manual window resize/minimize by hand; build on Linux and teammates' GPUs.
