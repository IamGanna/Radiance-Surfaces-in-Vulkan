# AI use log

## 2026-10-22 — Build skeleton
- Generated (Claude Code): repo scaffold + Vulkan 1.3 skeleton.
- Verified by script: `app --smoke` (0 validation messages).

## 2026-10-25 — INGP-RFL setup + snapshot inspector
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

## 2026-10-28 — PR #9 review + task sub-issues
- Generated (Claude Code): review of PR #9 (docs/interfaces.md); 38 sub-issues #10–#47 under
  #1–#6; README task-list link now points to issue #7.
- Verified by script: SH hemisphere-projection bias from the review (constant radiance 1.0 comes
  back as 1.25 / 0.88 / 0.58 at view cos 1.0 / 0.5 / 0.1).

## 2026-10-31 — #1 (Pattharakorn): skeleton check on RTX 3070 (#10, #12)
- Generated (Claude Code): nothing in the repo; ran the build/smoke test and drafted the #10/#12
  issue comments.
- Found: with Vulkan SDK 1.4.350 the build fails in vk-bootstrap v1.4.357 (`*LegacyNV` symbols
  missing from the 1.4.350 headers). Installed SDK 1.4.357.0 next to it; README's "1.3+" is not
  enough, reported in #12.
- Verified: one-command build clean; `app --smoke` on RTX 3070 Laptop (NVIDIA 616.56, Windows 11)
  0 validation messages, P5 0.027 ms, P6 0.042 ms; the skeleton picks the 3070 by itself (Intel
  UHD is the other GPU).
- Human checked (#10): drag-resize, maximize/restore, minimize/restore, shrink to title bar only:
  ImGui counter and stderr stayed at 0 validation messages.
