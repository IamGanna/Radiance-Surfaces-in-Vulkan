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

## 2026-10-28 — Thanakrit local data and Python setup
- Assisted (Codex): extracted the shared lego_ingp_rfl.zip into ignored data/lego/;
  created an ignored Python 3.13 virtual environment and installed tools/requirements.txt.
- Verified locally: inspect_snapshot.py succeeds on model.ingp (gzip msgpack,
  11,692,032 parameters); saved its output to data/lego/snapshot_inspection.txt.
  The archive includes mesh.ply, base.json, 400 baseline PNGs and 3 NPZ files.
  Git ignores both data/ and .venv/.
- Remaining: implement export_weights.py and reference.py, verify the weight layout against
  the matching INGP-RFL/tiny-cuda-nn source, and validate numerical output. This setup does
  not install INGP-RFL/pyngp or establish numerical correctness of network inference.

## 2026-10-28 — Thanakrit: weight export, NumPy reference, image fallback
- Generated (Codex): tools/export_weights.py, tools/reference.py,
  tools/validate_reference.py, tools/test_network_tools.py, docs/network_format.md;
  imageio/pillow dependencies. Fixed inspector compression detection for a one-byte input.
- Inspected public INGP-RFL d5054d5916f3fd9bb75199e5e28bff40972fc9e5 and its
  tiny-cuda-nn submodule 833aa0bb38a1a53bd54a19b5ab42cf330568e691, cloned only
  into ignored data/upstream/. The original training revision is still unknown.
- Verified real Lego snapshot: all 11,692,032 fp16 parameters accounted for exactly:
  10,240 MLP weights followed by 11,681,792 hash-grid features; exported 46,768,128
  bytes of float32 weights and documented offsets/digests/configuration in JSON.
  Generated deterministic 10k NeRF-world points/directions and traced NumPy outputs.
- Verification: 14 contract tests pass (analytic MLP/interpolation/SH cases,
  uint32 hash behavior, export roundtrip, corruption rejection, coordinate transforms,
  z-buffer visibility and oracle validation); pip check and git diff --check pass.
- CPU image fallback: downloaded only test transforms and views 104/105 from the
  NeRF Synthetic mirror linked in docs/network_format.md (with local attribution).
  Full 800x800 mesh-surface renders: PSNR vs black-background GT 30.80/30.52 dB;
  MAE vs supplied native INGP surface images 0.003081/0.003132 (all RGB pixels).
  These include mesh/visibility/sampling differences and are not per-point errors.
- Color-space finding: inspected upstream defaults to sRGB network training, whereas
  the renderer draft assumes linear network RGB. Reference exposes both rgb and
  rgb_linear; export records an explicit color-space assumption (override via CLI).
- Human to verify: confirm original training revision and linear_colors setting;
  obtain native INGP/tiny-cuda-nn output on the same 10k fixtures for pointwise MAE.
  No pyngp build is available locally; image fallback is not proof of <=1e-3 MAE.
  No GPU implementation, build, or Vulkan validation run is part of this Python task.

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

## 2026-11-29 — Project plan, AGENTS.md, README rewrite
- Generated (Claude Code): review of PR #48; docs/PLAN.md (steps from issues #10–#47);
  rewritten README.md; AGENTS.MD renamed to AGENTS.md and linked from CLAUDE.md (`@AGENTS.md`).
- Human to verify: the suggested owner split in docs/PLAN.md; that INGP-RFL can re-export the
  mesh at marching-cubes resolution 256.

## 2026-12-03 — #33 P4 G-buffer + #36 camera (Pattharakorn)
- Generated (Claude Code): src/core/mesh.{h,cpp} (INGP ASCII PLY loader, axis swap (z, x, y),
  GPU upload), buffer helpers + depth-aspect barrier in src/core/context.*, src/renderer/
  gbuffer, shading (P5 debug views, shaders/shade.comp), camera (quaternion free-fly, snap to
  test pose), P6 stand-in rewritten (G-buffer and P5 output follow the window size and are
  recreated on resize; --check-silhouette pins 800x800 and P6 scales it with the aspect kept;
  triangle/gradient stand-ins removed), `app --mesh-info`, `app --check-silhouette`,
  an ImGui fov slider, tools/check_mesh_load.py, tools/check_silhouette.py. Re-downloaded the NeRF Synthetic lego
  scene (UCSD link, resumed with curl) and re-pointed INGP-RFL's data junction to it.
- Decision, differs from the proposal and issue #33: the UV attachment is R16G16_UNORM, not
  RG16F (reason in CLAUDE.md, P4 line).
- Verified by script against NumPy / the photos, not by eye: mesh loader output identical to
  tools/check_mesh_load.py (1,394,944 vertices, 2,724,070 triangles, same bbox and normal-length
  range); G-buffer positions re-projected with the pose from transforms_test.json, max error
  0.0027 px over 197k/210k/118k texels (poses 0/10/100); coverage vs photo alpha IoU
  0.9911 / 0.9915 / 0.9863; `app --smoke` 0 validation messages (400 frames, resizes, vsync off,
  pose and debug-view changes); P4 0.64-0.69 ms at 800x800 on the RTX 3070 Laptop, vsync off.
- Found while checking: ImGui v1.92.0 reported a validation error (vkFlushMappedMemoryRanges size
  not a multiple of nonCoherentAtomSize, font-atlas update); fixed upstream in v1.92.1, so the
  tag was bumped instead of filtering the message. The first two build failures were Claude's
  own (shell escaping of \n in a generated edit; a missing GL_EXT_samplerless_texture_functions).
- Human checked (Pattharakorn): ran the app, tried it and the fov slider works.
- NOT checked by anyone yet: normals against a reference (only looked at in the debug view);
  free-fly feel, manual window minimize/maximize, AMD 860M and Linux. UV stays 0 until xatlas
  UVs exist (Kantinun, #25).

## 2026-12-04 — #35 P6 tonemap + ImGui, #37 ImGui controls (Pattharakorn)
- Generated (Claude Code): src/renderer/tonemap.{h,cpp} and shaders/tonemap.{vert,frag} (P6 is a
  fullscreen-triangle graphics pass: exposure, clamp / Reinhard, sRGB encode in the shader because
  the swapchain is UNORM; ImGui drawn in the same rendering scope), P5 output changed to RGBA16F
  and sampled by P6 (P5 -> P6 barrier with layout change, WAR barrier on the next frame's P5),
  P5 push constants {camPos, path, shDegree, debugView}, ImGui controls (path A/B greyed out until
  they exist, SH degree 0/1/2, debug view, exposure, tonemap, render size, fov, test pose),
  `app --check-tonemap` with an offscreen 8-bit capture of the same P6 pass, tools/check_tonemap.py,
  .gitignore fix (a trailing `# comment` on the silhouette_out/ line made that pattern not match).
- Decisions (Pattharakorn): one SH-degree selector (0 = diffuse only, 1, 2), no separate
  checkbox; debug data views bypass exposure / tonemap / sRGB; P6 is ours, not Kantinun's.
- Verified by script, not by eye: tools/check_tonemap.py recomputes the ramp in NumPy for four
  exposure / tonemap settings: max 1/255 difference, alpha 255 (PASS); silhouette check unchanged
  (reprojection max 0.0027 px, IoU 0.9911 / 0.9915 / 0.9863); `app --smoke` 0 validation messages
  with debug view, exposure, tonemap, render size, fov, resize and vsync all varied.
- Looked at (not a measurement): the normal view and the ramp as written by the capture; the uv
  view is black because the mesh has no UVs yet.
- Human checked (Pattharakorn): ran the app and went through the ImGui controls (debug views,
  exposure, tonemap, render size, fov, pose); shrinking and minimizing the window kept the
  validation counter at 0.
- NOT checked: Release timings (P4 1.0 ms / P5 0.014 ms / P6 0.017 ms in the Debug smoke run are
  not for the report), AMD 860M and Linux. Whether INGP-RFL trains in
  linear colour and writes sRGB PNGs is still an assumption (needs reference.py from Thanakrit).

## 2026-12-04 — #38 --capture-test-views, #40 timings to JSON, #45 GPU + driver (Pattharakorn)
- Generated (Claude Code): `app --capture-test-views` (r_<i>.png per test pose through the real P6
  pass, stb_image_write pinned to a commit via FetchContent) with `capture_info.json`, `app
  --benchmark` (warm-up, per-frame GPU timestamps, mean / median / min / max / p95 per pass as
  JSON, vsync off), src/core/results.{h,cpp} (GPU name + driver from
  VkPhysicalDeviceVulkan12Properties, statistics), GpuTimer::resultsSerial, README schema,
  tools/check_results.py. `--path A|B` is parsed but exits with an error until the baker / network
  exist (no silent placeholder images).
- Verified by script: check_results.py: 200 PNGs 800x800, silhouette vs the photo with the same
  index, worst IoU 0.9814 (the same render against other photos gives 0.91 / 0.70 / 0.48, so the
  index <-> pose pairing is really tested); JSON fields and statistics consistent (count = frames,
  min <= median <= p95 <= max, gpu_total = sum of passes); `driver_info` "616.56" equals the
  driver in the CLAUDE.md table; 0 validation messages in capture and benchmark (Debug).
- Found: Claude's generated edit broke string literals with "\n" again (same shell-escaping
  problem as in PR 2): fixed by hand; compile errors caught it.
- Found: three Release runs of the same benchmark gave P4 means of 2.1 / 2.8 / 3.9 ms (laptop
  GPU clocks / thermal state). The numbers in the report need a protocol (plugged in, fixed
  power mode, repeated runs, report the spread); a single run is not enough.
- NOT checked: AMD 860M and Linux; the PNGs' background (black) vs how INGP-RFL / the eval
  composites the photos' alpha: to agree with Thanakrit before computing PSNR.

## 2026-12-04 — INGP-RFL baseline timing, tools/bench_ingp_rfl.py (Pattharakorn)
- Generated (Claude Code): tools/bench_ingp_rfl.py (pyngp, Python 3.11): loads the trained lego
  snapshot, times INGP-RFL's volume (ray marching) and surface renderers at 1920x1080, one sample
  per pixel, on a fixed pose 0 and on all 200 test poses, writes JSON in the layout of the app's
  timings.json plus GPU clock / temperature / throttle reasons per block and the device -> host
  copy cost. README section.
- Read from INGP-RFL's scripts/run.py (not guessed): its evaluation uses a black background,
  snaps to pixel centres, 8 spp, min transmittance 1e-4, converts the linear render with
  linear_to_srgb before PSNR. This settles two open items of the earlier entries: the black
  background of our capture matches INGP-RFL's evaluation, and the render buffer is linear, so
  encoding sRGB in P6 is right. (Correction 2026-12-07: the network itself outputs sRGB-space RGB,
  INGP-RFL converts it to linear per sample; P5 must output `rgb_linear`, see network_format.md.) Its own results on lego: PSNR 31.92 dB (volume), 31.18 dB (surface).
- Verified by script: the timed setup first renders poses 0-2 (800x800, 8 spp) and compares with
  the PNGs INGP-RFL's own --test_transforms run saved: 74-77 dB (volume), 66-73 dB (surface); the
  script refuses to time below 40 dB.
- Result (RTX 3070 Laptop, driver 616.56, two runs after letting the GPU cool): pose 0 at
  1920x1080 median 104.6 / 103.5 ms (volume), 84.3 / 85.0 ms (surface); mean over the 200 test
  poses 147 / 139 ms (volume), 119 / 119 ms (surface). Pose 0 repeats within 1 %; all-poses mean
  within 6 %. Device -> host copy of the image 3.7-7.5 ms is inside these numbers (the app's
  numbers are GPU-only timestamps).
- Found: the GPU sat at 91-94 C with its SM clock at 210 of 2100 MHz (throttle reason 0x20, thermal)
  during the first attempts; the same code then gave 98 ms and 470 ms for volume. That also explains
  the run-to-run spread of the app's own P4 numbers. Even in the good runs the clock moved between
  800 and 1600 MHz, so every benchmark needs the clock / temperature recorded next to it.
- Implication for the targets (arithmetic, nothing measured for our renderer yet): 10x faster than
  the volume baseline at pose 0 means <= 10.5 ms, vs the surface renderer <= 8.4 ms. Our budgets
  (path A 8 ms, path B 16.6 ms) fit that for path A; path B at 16.6 ms is only ~6x the pose-0
  volume time and ~8.8x the all-poses mean. To be discussed with the team.
- NOT checked: other GPUs, whether the app's benchmark should also cycle all test poses (it
  measures a fixed pose 0, like `passes` here), recording clocks inside the app's own JSON.

## 2026-12-06 — benchmark over all test poses, GPU clock and temperature (Pattharakorn)
- Generated (Claude Code): `app --benchmark` now times two blocks like tools/bench_ingp_rfl.py (a
  fixed pose, then `--pose-cycles` passes over all 200 test poses, JSON key `all_poses`), waits for
  an NVIDIA GPU to cool (`--cool-to`, `--cool-timeout`) and samples its SM clock, temperature and
  throttle reasons once a second *during* each block on a thread (`GpuSampler`, via nvidia-smi;
  null for other vendors). check_results.py and the README schema cover the new fields.
- Verified: build Debug + Release without warnings from our code; check_results.py PASS (5 x 200
  frames in `all_poses`, counts equal frames); 0 validation messages (Debug).
- Found: a first version read the clock after the block and saw 525 MHz / P5 (GPU idle again),
  which is not what the block ran at; hence the sampler during the block.
- Result (RTX 3070 Laptop, driver 616.56, Release, 1920x1080, debug normal view, four runs on a
  cool GPU, SM clock 1290-1800 of 2100 MHz, 61-67 C, throttle reasons 0x4 / 0x404 = power cap):
  P4 fixed-pose mean 0.931-0.944 ms (1.4 % spread), P4 mean over all poses 1.30-1.35 ms. Compare
  the 2.1 / 2.8 / 3.9 ms of earlier runs on a throttled GPU (91-94 C): the earlier spread was
  thermal, not noise of the code. These are the debug-view pipeline (P4 + trivial P5), not path A / B.
- NOT checked: an AMD or Intel GPU (clock sampling is NVIDIA only), Linux, path A / B timings.

## 2026-12-06 — Thanakrit, cross-PC handoff
- Codex integrated the October Python tools with main at 1ced6b0, keeping both
  teams' log entries and a single imageio dependency plus Pillow.
- Clarification to the Dec 4 timing entry. A linear render buffer alone does
  not establish the raw network RGB space. In the inspected INGP-RFL revision,
  src/testbed_nerf.cu (around line 2288) converts sRGB to linear before
  accumulation when training.linear_colors is false. Use rgb_linear for a
  linear P5 output. Confirm the training setting before final evaluation.
## 2026-12-07 — #20, #21, #22 and path B of #34: network.glsl, loader, test pass, P5 path B (Pattharakorn)
- Generated (Claude Code): shaders/common/network.glsl (hash grid, density MLP, direction SH, colour MLP,
  one fp32 implementation), src/network/network.{h,cpp} (loads network.json + network.bin into a
  storage buffer + 256-byte uniform buffer, refuses another architecture), shaders/network_test.comp +
  src/network/network_test.cpp (`app --test-network`), tools/check_network.py (prepare / compare),
  shaders/shade_b.comp + `Shading::initPathB` (P5 path B), `--path B` for capture and benchmark, UI radio
  button, README / network_format.md text, check_results.py accepts path B and prints its PSNR.
- Verified: `check_network.py compare` on the 10,000-sample fixture of tools/reference.py (same snapshot,
  SHA-256 checked): RGB max abs 1.9e-5 (mean 4e-7), density MLP output 5.4e-4, hash grid encoding 2.2e-4,
  direction SH 1e-6; Debug build, 0 validation / sync-validation messages in --test-network, the 200-image
  capture, the benchmark and --smoke.
- Verified independently of the NumPy code: pyngp (INGP-RFL's own build) reports training.linear_colors =
  False; its surface render on poses 0/10/100 matches NumPy `rgb_linear` (mean abs error 0.007-0.009,
  0.2 without the conversion; flipping the view direction raises it to 0.028).
- Result (path B, 200 test poses, 800x800, 1 sample per pixel, mesh from the same snapshot): PSNR against
  the photos 28.84 dB, INGP-RFL's surface renders 31.57 dB, so the gap is 2.74 dB (target: within 2 dB).
  Poses 104/105 give 30.80/30.52 dB, the same as the NumPy-on-CPU fallback in PR #53. 38-62 % of the
  squared error is at silhouettes (INGP-RFL averages 8 samples per pixel, we take one): anti-aliasing is
  the obvious next step, not tried yet.
- Speed, first version (scalar float loads, arrays of 64 floats per thread): fixed pose 0 P5 10.4-11.1 ms,
  P5 mean over all poses 15.1 ms (cooled GPU, total 16.65 ms: at the limit of the 16.6 ms target).
- Optimised the shader (same arithmetic, same results): weights read as vec4, vectors kept as vec4 arrays,
  the 64 hidden neurons of the layers that are used once are pushed straight into the next layer's
  accumulators instead of being stored, loops unrolled, and the 40 KB of MLP weights copied to shared
  memory once per 16x16 workgroup (first version; see Kantinun's fp16 change below: loader refused a GPU with < 40960 B shared memory or < 256 invocations
  per group). Stand-alone test, 2.07 M identical samples: 74 -> 50.7 (vec4, no stored layers) -> 29.2 ms
  (shared memory). check_network.py compare unchanged (RGB max abs 1.9e-5), same 28.84 dB PSNR, 0
  validation messages (Debug --test-network, 200-image capture, --smoke).
- Timing after that (RTX 3070 Laptop, driver 616.56, Release, 1920x1080, GPU timestamps, 61-69 C, clock
  1455-1590 MHz, power cap only): fixed pose 0 (1000 frames) P4 1.22 + P5 3.96 + P6 0.03 = 5.21 ms mean (p95
  5.41); all poses (5 x 200 frames) P4 1.50 + P5 4.91 + P6 0.03 = 6.44 ms mean (median 6.38, p95 7.68, max
  8.08). Three runs (cooled GPU, 65-70 C, clock 1545-1590 MHz): fixed pose 0 total mean 5.21 / 5.18 / 5.25 ms (1.4 % spread, P5 3.96 / 3.98 / 4.04); all poses total mean 6.44 / 6.68 / 6.97 ms, median 6.38 / 6.09 / 6.16, p95 7.7 / 7.4 / 7.6. Runs 2 and 3 each contain one frame of ~50 ms (max 52 / 51 ms) that lifts their means; the cause was not investigated, so report the median next to the mean. Against the INGP-RFL baseline (wall clock incl. the 3.7-7.5 ms
  device->host copy, so not like for like): ~16-20x faster than its volume / surface renderers at pose 0
  and ~18-23x over all poses.
- NOT checked: AMD / Intel GPU, Linux (the shared-memory size and workgroup limits are the likely trouble), fp16 (#23). Original issue #18's per-point comparison with a native oracle is still open (pyngp has no
  point query).

## 2026-12-07 — Kantinun's fp16 shared-memory fix to path B, rerun on the RTX 3070 (Pattharakorn)
- Kantinun pushed e97019b to PR #55: the MLP weights are kept in shared memory as packed fp16 (20 KB instead
  of 40 KB, so they fit the AMD 860M's 32 KB), the loader asks for >= 20480 B, the --test-network readback has
  a COPY -> HOST barrier, unused includes / a member were removed, NET_SET must be defined by the shader.
- Reviewed (Claude Code) and rebuilt: fp16 is exact here (the snapshot's weights are fp16, network.bin only
  widened them), `check_network.py compare` is identical to the fp32 version (RGB max abs 1.87e-5); Debug
  --test-network, --smoke and the 200-image path B capture: 0 validation messages, PSNR unchanged (28.84 dB).
- Timing on the RTX 3070 Laptop (driver 616.56, Release, 1920x1080, three runs, 69-76 C, clock 1425-1470 MHz):
  fixed pose 0 total mean 5.45 / 5.41 / 5.79 ms (P5 4.12 / 4.10 / 4.43); all poses total mean 6.77 / 7.21 /
  6.73 ms, median 6.68 / 6.61 / 6.47, p95 8.2 / 8.4 / 8.1; runs 2 and 3 have one slow frame each (68 / 27 ms).
  The fp32 version measured 5.18-5.25 ms and medians 6.1-6.4 ms with the clock at 1545-1590 MHz and 65-70 C, so
  fp16 is at most a few percent slower on this GPU, partly the lower clock of these runs; the gain is that it
  runs on GPUs with less shared memory.
- NOT checked: the AMD 860M itself (Kantinun's machine), Linux.

## 2026-12-07 — Baker P1-P3 (#25-#32)
- Generated (Claude Code): xatlas in CMake (FetchContent, pinned commit), src/baker/ (uv_atlas,
  baker), shaders uv_raster.vert/.frag (P1), bake_sh.comp (P2), dilate.comp (P3), common/sh.glsl,
  `app --bake`, tools/check_bake.py (selftest + compare). Mesh UVs as a second vertex buffer.
- P2 fits the SH by least squares in world axes (selftest: the plain hemisphere projection gives
  1.25 / 0.87 / 0.57 for a constant 1.0, least squares gives 1.0 exactly and does not depend on the
  tangent frame). P2 runs in row chunks to stay under the Windows 2 s GPU timeout.
- Problems found while running: xatlas did not finish on the whole mesh (> 30 min); fixed by
  splitting faces on a grid (xatlas per-face material). xatlas skips zero-area faces (1e-5 of the
  area). The 256 mesh exported for xatlas was too coarse: path B on it scored 23.18 dB, path A
  23.09 dB (so the bake itself loses only 0.09 dB).
- Human decision (Kantinun): switch back to the 512 mesh (8x8x8 grid, xatlas 97 s, 220,905 charts)
  and bake at 4096 (2048 gives 24.42 dB).
- Verified: check_bake.py compare PASS on 100 random texels (worst 0.52 of the fp16 tolerance);
  Debug bake 0 validation messages. AMD 860M, 4096: P1 16 ms, P2 16 s, P3 85 ms.
- NOT checked: the bake on the RTX 3070 / Linux.

## 2026-12-07 — Path A rendering (#34) and evaluation (#41-#46)
- Generated (Claude Code): shaders/shade_a.comp (SH textures sampled bilinearly at the G-buffer
  UV, evaluated toward the camera), path A loading in shading.cpp, `--path A` with --atlas /
  --sh-degree / --dirs in main.cpp, eval/metrics.py (PSNR, SSIM), eval/run_all.py (captures,
  benchmarks, ablations, plots, target check).
- Verified: 200 test views in Debug, 0 validation messages; smoke test 0 messages. Silhouette IoU
  floor in check_results.py lowered 0.97 -> 0.93 after measuring (right pose 0.943-0.97, wrong
  pose 0.905).
- Result (AMD 860M, Release, 1080p): path A 28.11 dB / SSIM 0.934, 7.41 ms per frame (target 8 ms
  met); path B 28.84 dB, 25.75 ms (target 16.6 ms not met on this iGPU). Ablations: SH degree
  0/1/2 = 27.17 / 27.90 / 28.11 dB; 16-128 directions 28.05-28.11 dB; atlas 2048 24.42 dB.
- NOT done: LPIPS (needs PyTorch), the 10x speed-up check (needs the RTX 3070 run).

## 2026-12-07 — eval/run_all.py on the RTX 3070 and an anti-aliasing experiment (Pattharakorn)
- Ran (Claude Code): `eval/run_all.py --ingp-ms 104` on main at e4d3370 (RTX 3070 Laptop, driver
  616.56, Release, 1920x1080). Output kept in results/rtx3070/no_aa_run/ (summary.md / .json,
  timings.png, ablations.png; logs in results/rtx3070/logs/).
- Result: path A total 2.17 ms at pose 0 (P4 1.94, P5 0.19, P6 0.03), 2.21 ms over all poses; path B
  5.92 ms (P5 4.19), 7.74 ms over all poses. Speed-up of path A vs INGP-RFL's volume render at pose 0
  (104 ms, wall clock incl. its copy to the host): 48x. Quality over the 200 test views: path A 28.12 dB /
  SSIM 0.934, path B 28.84 dB / 0.947, INGP-RFL surface 31.57 dB / 0.961 (all measured by eval/metrics.py
  on our black-background captures). Ablations match the 860M within 0.02 dB. Targets: both times and
  the 10x speed-up met; path A PSNR 28.12 < 29.18 not met.
- Measured (one-off script, our compositing, 200 poses): INGP-RFL scores 31.57 (surface) / 32.22 dB
  (volume) under eval/metrics.py, vs 31.18 / 31.92 from its own run.py. Human decision (Pattharakorn):
  keep the documented target 29.18 dB (our own trained model, run.py surface 31.18 - 2 dB); the paper's
  numbers are not the reference because our model is the 10k-step preset.
- Experiment (offline, not merged; replaced by the in-app SSAA of the next entry): 38-62 % of path
  B's squared error is at silhouettes (1 sample per pixel; INGP-RFL takes 8). A temporary
  `--capture-scale N` and eval/supersample.py (averages N x N pixels in linear light, then scores). 2x2 supersampling:
  path A 28.12 -> 29.48 dB, path B 28.84 -> 30.26 dB. Cost measured at 3840x2160 (pose 0): path A
  P4-P6 3.74 ms (still within 8 ms), path B P5 alone 14.0 ms median / 17.6 ms mean, total ~21 ms mean
  (above 16.6 ms). So 2x2 supersampling would fit path A only.
- Human decision (Pattharakorn): do not implement anti-aliasing until the team decides.
- Also fixed (Claude Code), reported by Thanakrit: tools/check_network.py printed the fixture drift but
  passed anyway. It now fails on a stale fixture (NPZ colours != reference.py by > 1e-4) and when
  inputs.bin was not prepared from the NPZ. Verified: real fixture PASS (drift 0), fixture with rgb
  shifted by 1e-3 FAIL, NPZ with other positions FAIL.
- NOT checked: a 3x3 factor, the cause of the occasional single slow frames (27-68 ms) seen in some
  path B runs.

## 2026-12-07 — 2x2 supersampling (SSAA) for path A, results per GPU (Pattharakorn)
- Human decision (Pattharakorn): implement anti-aliasing for path A now (the team had not answered).
- Generated (Claude Code): `ssaa` in src/main.cpp. P4 and P5 render at 2x the output size per axis
  (3840x2160 for 1080p, 1600x1600 for the 800x800 captures); P6 is unchanged: its one bilinear tap
  per output pixel lands exactly on the corner shared by a 2x2 block, so the sampler weights the four
  samples 1/4 each, in linear light before exposure and tonemap (an exact box filter; the P5 output is
  RGBA16F, which Vulkan requires to support linear filtering). Only factor 2 is offered because only
  there the single tap is exact. `--ssaa 1|2` for capture and benchmark, UI "anti-aliasing", --smoke
  toggles it; timings.json / capture_info.json record `ssaa`, `render_extent` (what P4 / P5
  process) and `output_extent`. eval/run_all.py runs path A with 2x2 (`--ssaa-a`, default 2), keeps a
  "path A, no AA" row, path B stays at 1 sample (2x2 measured ~21 ms, over its 16.6 ms budget).
  The temporary `--capture-scale` and eval/supersample.py were removed.
- Verified: Debug builds, 0 validation / sync-validation messages in --smoke (SSAA on and off, window
  resizes), --check-tonemap (PASS), --check-silhouette (PASS, IoU 0.986-0.992) and the 200-view path A
  capture with --ssaa 2. That capture scores 29.48 dB, the same as the offline average of the 2x
  captures, so P6 averages as intended. `--ssaa 3` is refused.
- Result (`eval/run_all.py --out results/rtx3070 --ingp-ms 104`, RTX 3070 Laptop, driver 616.56,
  Release, 54-70 C, SM clock 1410-1800 MHz, power cap only): path A with 2x2 SSAA 29.48 dB / SSIM
  0.944 (no AA 28.12 / 0.934), 3.60 ms at pose 0 (P4 3.08, P5 0.46, P6 0.06), 3.50 ms over all poses;
  path B 28.84 dB, 5.72 ms / 7.87 ms (median 6.76; one frame of 99 ms in the all-poses block, cause
  not investigated). All four targets met: path A <= 8 ms, path B <= 16.6 ms, 28.9x faster than
  INGP-RFL's volume render at pose 0 (wall clock incl. its copy to the host), path A PSNR 29.48 >=
  29.18 dB. Ablations with SSAA: SH degree 0/1/2 = 28.18 / 29.18 / 29.48 dB; directions 16-128
  29.42-29.48; atlas 2048 26.49 dB.
- results/ is now one folder per GPU (results/README.md): rtx3070/ (this run; no_aa_run/ = the run
  before SSAA), radeon860m/ (Kantinun's run, moved, made before SSAA existed), rtx4070super/
  (Thanakrit, not run yet).
- NOT checked: SSAA on the AMD 860M (path A took 7.41 ms there without it; 2x2 renders 4x the pixels,
  so it may not fit 8 ms: `--ssaa-a 1` keeps the old setting), Linux.

## 2026-12-08 — RTX 4070 SUPER benchmark (Thanakrit)
- OpenCode ran the full Lego evaluation on `a17c69c` (driver 610.88, Windows 11
  Home build 26200, Vulkan SDK 1.4.363.0, Release). Regenerated the atlas from
  the full 2,724,070-triangle mesh so Path A used the same geometry as Path B
  and the other GPU runs.
- All seven distinct bakes passed the 100-texel NumPy check, and
  `check_results.py` passed for all three main 200-view captures and 1080p
  benchmarks. The 10,000-sample network and tonemap checks passed against
  NumPy. Debug network, tonemap and both paths reported zero validation
  messages.
- Path A with 2x2 SSAA: 2.344 ms at pose 0, 2.332 ms over all poses, 29.48 dB.
  Path A without AA: 1.220 ms / 1.254 ms, 28.11 dB. Path B:
  2.710 ms / 3.145 ms, 28.84 dB. The 29.18 dB project target uses INGP-RFL's
  native surface score; with both PNG sets scored by `eval/metrics.py`, the
  gap is 2.10 dB.
- Built and ran the native INGP-RFL Python module (`d5054d5`, CUDA 13.0,
  Python 3.11). Its volume median at pose 0 was 49.4466 ms, including
  readback, for 21.1x vs Path A's mean GPU time. Added the measured baseline
  to the Vulkan report after timing each renderer separately. Native archive
  verification passed for both modes on poses 0–2 (65.8 dB or higher).
