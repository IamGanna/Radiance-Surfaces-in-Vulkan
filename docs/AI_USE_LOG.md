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

## 2026-10-25 — INGP-RFL setup + Prompt 2 step 1: snapshot inspector
- Generated (Claude Code): tools/inspect_snapshot.py (detects gzip/zlib/zstd/raw from magic
  bytes, prints the msgpack key tree), tools/requirements.txt. Set up INGP-RFL outside the repo
  (E:\INGP-RFL): CUDA 12.8 toolkit next to 13.3 (no driver), Python 3.11 venv, VS 2022 generator,
  `-DCMAKE_POLICY_VERSION_MINIMUM=3.5` for CMake 4, sm_86.
- Found by inspecting real files, not assumed: snapshot is gzip msgpack (not zstd), weights fp16
  (`params_type: __half`, 11,692,032 params); hash grid 8 levels × 4 features, 2^19 table, base
  res 16; same network config as INGP-RFL's configs/nerf/base.json. NeRF dataset transform
  scale 0.33, offset 0.5; exported mesh is in NeRF world space (bbox edge −1.515 = −0.5/0.33).
- Caught by the inspector: the first lego model (prebuilt instant-ngp GUI, folder drag-and-drop)
  trained on all 400 images incl. test (`n_images: 400`, paths `./test/...`) — unusable for
  PSNR; only used to develop the format tools.
- Version pins needed (old submodules): pybind11 2.10.1 → Python ≤ 3.11; numpy < 2 and
  opencv-python-headless < 4.11 in the INGP-RFL venv.
- Trained lego with INGP-RFL (RTX 3070 Laptop, CUDA 12.8): run_geometry.sh "synthetic" preset
  (RFL, Laplacian Volume, 10k steps), train split only. 219 s, loss 0.0047 → 0.00034, no
  divergence. Mesh: marching cubes res 512, thresh 7.258 → 1.39 M verts / 2.72 M tris (needs
  decimation before xatlas). Inspector on the RFL snapshot: n_images 100 (train only), same
  n_params (11,692,032) and network layout as stock instant-ngp; only diff is
  `rgb_network.composite_normal: false`.
- Baseline (a), `run.py --test_transforms`, 200 test views, 800×800, black background:
  INGP-RFL surface rendering PSNR 31.18 dB (min 26.72), SSIM 0.957; volume rendering
  31.92 dB, SSIM 0.961. Path A target (≤ 2 dB gap vs surface rendering): ≥ 29.18 dB.
  Renders copied to data/lego/ingp_rfl_test/. Checked view 10 side by side with the GT photo.
  Lower than the paper's numbers because this is the 10k-step geometry preset (Laplacian on).
  Speed baseline still to measure: the 1.5 img/s here includes PSNR and multi-spp, not ms/frame.

## 2026-10-26 — W1 (Pattharakorn): G-buffer + P5 interfaces
- Generated (Claude Code): docs/interfaces.md draft (frames, render extent, mesh cache format,
  G-buffer formats, P5 descriptor sets + push constants, SH basis/packing/direction, network.glsl
  signature, P6 capture rules, per-pass sync table, timestamp labels);
  tools/check_mesh_alignment.py; imageio added to tools/requirements.txt. Paper summary for the
  team from the arXiv full text (2501.18627v2).
- Found by reading INGP-RFL source + data, not assumed: mesh export undoes scale/offset but not
  the xyz<-yzx axis cycle (marching_cubes.cu ~l.893) → NeRF world = (mesh.z, mesh.x, mesh.y).
  Verified by projecting the mesh into test views 0/10/100: silhouette IoU 0.984/0.981/0.972 vs
  photo alpha (0.34–0.43 without the swap). Network input conversion from nerf_loader.h l.92–152.
- Design changes vs. proposal: UV target R16G16_UNORM instead of RG16F (half-float step ≈ 2 texels
  at 4K); P5 reads the G-buffer with texelFetch on sampled images (no storage-format requirement).
- Human to verify: Kantinun to agree §3/§6/§7 of interfaces.md; Thanakrit to confirm linear vs
  sRGB (§8); numbers quoted from the paper to be checked in the PDF before use in the report.
