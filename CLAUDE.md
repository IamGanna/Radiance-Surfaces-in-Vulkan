# Radiance Surfaces in Vulkan — project context

Agent rules (plan first, no git commits, no new dependencies): @AGENTS.md
Step-by-step project plan: docs/PLAN.md

## What this is
Term project for 2110479 Computer Graphics (Chulalongkorn), team of 3, 5 weeks.
We take a scene trained with Radiance Surfaces (Zhang et al., SIGGRAPH 2025, code: INGP-RFL,
built on Instant NGP) and render it in real time with Vulkan, without ray marching.

Two rendering methods, compared on the same frame:
- Path A: bake view-dependent radiance into spherical-harmonics (SH, degree 0–2) textures on
  the extracted mesh, then shade each pixel from those textures.
- Path B: rasterize the mesh, then run the trained network (hash-grid encoding + MLP) once per
  pixel at the surface point. No bake.

Targets: path A ≤ 8 ms/frame at 1080p, path B ≤ 16.6 ms, ≥ 10× faster than INGP-RFL's
ray-marched render, path A within 2 dB PSNR of it.

## Pipeline (pass names are used everywhere: code, timestamps, report)
Offline, once (CUDA, not our code): train INGP-RFL → snapshot + level-set mesh → xatlas UVs.
Baker (run once per scene):
- P1 UV-space raster (graphics): mesh drawn with UV as position → posTex RGBA32F, nrmTex RGBA16F
- P2 Field eval + SH projection (compute): per texel, N hemisphere directions → network → SH
  coefficients → 7 × RGBA16F images (27 floats at degree 2)
- P3 Seam dilation (compute) → SH textures saved to disk
Renderer (every frame):
- P4 G-buffer (graphics): depth D32F, UV RG16_UNORM, world pos RGBA32F, normal RGBA16F
  (UV is UNORM, not the proposal's RG16F: a half float's step near 1.0 is 2^-11, about 2 texels
  of a 4096 atlas, which would make path A sample the wrong texel and corrupt the atlas-size
  ablation; UNORM16 has a uniform 1/65535 step and atlas UVs are in [0,1].)
- P5 Shading (compute): path A = evaluate SH in view direction; path B = run network live
- P6 Tonemap + ImGui (graphics) → swapchain

## Hard rules (from the course; breaking these costs points)
- Vulkan 1.3+ is the core. No game engine. Shaders in GLSL compiled to SPIR-V.
- Validation layers + synchronization validation ON in debug builds, always. Zero validation
  errors is a grading criterion — never silence or filter them; fix them.
- Every pass gets GPU timestamp queries (vkCmdWriteTimestamp2). Report ms per pass with vsync
  off. Never report FPS from an overlay alone.
- Every GPU result is checked against the Python/NumPy reference, never by "looks right".
- One-command build: `cmake -B build && cmake --build build`. Dependencies via CMake
  FetchContent, except the Vulkan SDK.
- Only datasets/assets with clear licenses (NeRF Synthetic). Do not commit INGP-RFL source or
  trained snapshots into this repo.

## Stack
C++20, CMake ≥ 3.24, Vulkan SDK 1.3+, vk-bootstrap, VMA, volk, GLFW, glm, Dear ImGui
(Vulkan backend with dynamic rendering, v1.92.1: v1.92.0 fails validation on font-atlas
updates), nlohmann/json, xatlas, stb_image_write. Vulkan 1.3 features used:
dynamicRendering, synchronization2. Optional: shaderFloat16 (fallback fp32),
VK_EXT_conservative_rasterization (fallback: extra dilation in P3).
Python 3 (numpy, msgpack, zstandard, imageio, scikit-image, lpips) for tools/ and eval/.
Target platforms: [Windows 11 + Linux].

## Our GPUs
Report every timing with the GPU and driver from this table. The build needs Vulkan SDK
≥ 1.4.357 (vk-bootstrap v1.4.357 does not compile against 1.4.350 headers).

| Who | GPU | Driver | OS | Vulkan SDK |
|---|---|---|---|---|
| Pattharakorn | NVIDIA GeForce RTX 3070 Laptop GPU (8 GB) | 616.56 | Windows 11 | 1.4.357.0 |
| Kantinun | AMD Radeon 860M (iGPU) | TODO (#12) | TODO | TODO |
| Thanakrit | TODO (#12) | | | |

## Repo layout
src/core/       Vulkan context, swapchain, frame loop, timestamps, buffers/images helpers
src/baker/      P1–P3
src/renderer/   P4–P6
src/network/    loading weights, shared host-side structs
shaders/        *.vert/*.frag/*.comp; shaders/common/ for shared includes (network.glsl, sh.glsl)
tools/          Python: export_weights.py, reference.py (NumPy network)
eval/           Python: metrics, ablation runners, plots
data/           (gitignored) snapshots, meshes, baked textures
docs/AI_USE_LOG.md
docs/PLAN.md    step-by-step project plan (mirrors the GitHub issues)
AGENTS.md       rules for AI agents

## Working style
- Small steps that build and run. After each change: build, run, check validation output.
- network.glsl is shared by P2 and path B — one implementation, verified once.
- Keep pass code and timestamp labels named P1–P6.
- When you are unsure about a file format (Instant NGP snapshot layout, weight padding),
  inspect the real file and print its structure. Do not guess.
- Append an entry to docs/AI_USE_LOG.md for every task: date, what was generated, what a human
  had to fix or verify.
- Explain non-obvious Vulkan sync (barriers, layouts) in a short comment; we must defend every
  design choice in the Q&A.
