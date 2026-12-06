# Radiance Surfaces in Vulkan

Real-time Vulkan renderer for scenes trained with Radiance Surfaces (INGP-RFL). See `CLAUDE.md`
for the project plan 


## Requirements
- Vulkan SDK 1.4.357 or newer (vk-bootstrap header requirement), with `VULKAN_SDK` set and `glslc` included
- GPU and driver with Vulkan 1.3 (`dynamicRendering`, `synchronization2`)
- CMake ≥ 3.24, a C++20 compiler (tested: MSVC / VS 2022 Build Tools on Windows 11)
- Internet on first configure (dependencies come from FetchContent)

## Build and run
```
cmake -B build
cmake --build build
build/Debug/app.exe          # Windows (multi-config); build/app on Linux
```
Debug builds enable validation + synchronization validation; messages go to stderr and the
count is shown in the ImGui window. Release: `cmake --build build --config Release`.

Run from the repository root with `data/lego/mesh.ply` and
`data/nerf_synthetic/lego/transforms_test.json` in place, including for the smoke test.
`app --smoke` runs 400 frames while resizing the window and switching vsync off, then prints
per-pass GPU ms and the validation message count (non-zero exit if any messages).

Other modes (run from the repository root; they read `data/lego/mesh.ply` and
`data/nerf_synthetic/lego/transforms_test.json`, which are not in the repo):
- `app --mesh-info [mesh.ply]` parses the mesh without a GPU and prints counts and bounding box;
  `python tools/check_mesh_load.py` prints the same numbers from NumPy.
- `app --check-silhouette <dir>` renders test poses 0/10/100 at 800x800 and dumps the G-buffer;
  `python tools/check_silhouette.py <dir>` reprojects the stored positions with the pose from
  `transforms_test.json` and computes the IoU of the coverage with the photos' alpha. It also
  saves what P6 shows for each data debug view (`p6_<pose>_<view>.ppm`).
- `app --check-tonemap <dir>` pushes a known HDR ramp through P6 (four exposure / tonemap
  settings, 8-bit result); `python tools/check_tonemap.py <dir>` recomputes it in NumPy and
  accepts at most 1/255 difference.

- `app --capture-test-views <dir> [--path A|B|debug]` renders every test pose at 800x800 through
  the real P6 pass and writes `<dir>/r_<i>.png` (the dataset's own names: pair with
  `test/r_<i>.png`) and `<dir>/capture_info.json`. 8-bit RGB, background black, sRGB-encoded for
  paths A/B. `--path A` and `B` exit with an error until the baker / network exist; `debug` writes
  the normal view and is what exercises the pipeline today.
- `app --benchmark [timings.json] [--frames N] [--warmup N] [--render-size WxH] [--pose I]` runs
  with vsync off at a fixed camera (defaults: 1000 frames after 100 warm-up frames, 1920x1080,
  pose 0) and writes per-pass GPU times (below). Use a **Release** build for numbers that go in the
  report; a Debug run says so in the file.
- `python tools/check_results.py <capture_dir> <timings.json>` checks both outputs (PNG count,
  size and silhouette against the photo with the same index; JSON fields and statistics).

- `py -3.11 tools/bench_ingp_rfl.py [--out ingp_timings.json]` times INGP-RFL's own renderer
  (volume = ray marching, surface = RFL's surface mode) on the same test poses; the baseline of the
  "10x faster" target. It needs the Python that built `pyngp` (3.11), not the project venv, the
  INGP-RFL folder (`--ingp-root`, default `E:\INGP-RFL`) and its trained `model.ingp`. First it
  renders poses 0-2 with the evaluation's settings and requires >= 40 dB against the images
  INGP-RFL's own `--test_transforms` run saved; then it waits for the GPU to cool and times a fixed
  pose 0 (`passes`, comparable to `app --benchmark`) and one render per test pose (`all_poses`).
  The JSON has the same layout as `timings.json` plus `gpu_state` (clock, temperature and throttle
  reasons around each block). Its times are wall-clock times of `Testbed.render()` and contain the
  device -> host copy of the image (`d2h_copy_ms`, measured separately, not subtracted).

### Results file schema (version 1)
`timings.json` (`capture_info.json` carries the same `schema`, `scene`, `path`, `gpu` keys):
```json
{
  "schema": 1, "scene": "lego", "path": "debug", "debug_view": 1,
  "render_extent": [1920, 1080], "window_extent": [1280, 720],
  "vsync": false, "present_mode": "IMMEDIATE", "pose": 0,
  "frames": 1000, "warmup_frames": 100,
  "gpu": { "name": "NVIDIA GeForce RTX 3070 Laptop GPU", "driver_name": "NVIDIA",
           "driver_info": "616.56", "driver_version_raw": 2584608768, "vendor_id": 4318,
           "device_id": 9373, "vulkan_api": "1.4.351", "os": "Windows", "build": "Release" },
  "passes": { "P4 gbuffer": { "count": 1000, "mean_ms": 0, "median_ms": 0, "min_ms": 0,
                              "max_ms": 0, "p95_ms": 0 }, "P5 shading": {}, "P6 tonemap+ui": {} },
  "gpu_total": { "...": "same statistics, sum of the passes per frame" },
  "frame_wall_ms": { "...": "same statistics, CPU time between two frames" },
  "notes": "..."
}
```
`gpu.driver_info` is the number in the "Our GPUs" table of CLAUDE.md. Times are GPU timestamps
(`vkCmdWriteTimestamp2`); `p95_ms` is nearest-rank. P6 includes the ImGui overlay.

Controls: WASD move, Q/E down/up, Shift faster, hold the right mouse button to look. The ImGui
window has:
- shading: path (A and B are greyed out until the baker / network exist, so only "debug" works
  now), SH degree 0 (diffuse only) / 1 / 2 (path A only), debug view;
- display (P6): exposure in EV, tonemap (clamp / Reinhard), render size (window / 800x800 /
  1920x1080). The debug data views (coverage, normal, position, uv) skip exposure, tonemap and
  the sRGB encode, because they are already colours; "hdr ramp" is radiance and goes through
  them;
- camera: test pose, fov.

P6 does the sRGB encode itself because the swapchain format is B8G8R8A8_UNORM (no automatic
encode); the NumPy check above covers that formula.

## Image evaluation

See [eval/README.md](eval/README.md) for dependencies, dataset attribution, background
handling and commands to compare PNG folders with PSNR, SSIM, AlexNet LPIPS and FLIP.
