# Radiance Surfaces in Vulkan

A real-time Vulkan renderer for scenes trained with Radiance Surfaces
(Zhang et al., SIGGRAPH 2025, code: INGP-RFL). It draws the trained scene without ray marching.

Term project for 2110479 Computer Graphics, Chulalongkorn University.

## How it works

We compare two ways to draw the same frame:

- **Path A (baked):** store the view-dependent color in spherical-harmonics (SH) textures on the
  mesh once, then read those textures for each pixel.
- **Path B (live):** draw the mesh, then run the trained network (hash grid + small MLP) once
  for each pixel. Nothing is baked.

| Target | Goal |
|---|---|
| Path A frame time at 1080p | 8 ms or less |
| Path B frame time at 1080p | 16.6 ms or less |
| Speed vs INGP-RFL's ray-marched render | at least 10x faster |
| Path A quality vs INGP-RFL | within 2 dB PSNR |

The passes are named P1 to P6. The names are used everywhere: code, timestamps, report.

Baker (runs once per scene):
- P1 UV-space raster (graphics): the mesh drawn with its UVs as positions, giving the position
  and normal of every texel.
- P2 field eval + SH projection (compute): for each texel, run many view directions through the
  network and fit SH coefficients (27 numbers at degree 2, stored in 7 RGBA16F images).
- P3 seam dilation (compute): fill the empty texels around each UV chart, then save to disk.

Renderer (every frame):
- P4 G-buffer (graphics): depth D32F, UV RG16_UNORM, world position RGBA32F, normal RGBA16F.
  UV is UNORM, not RG16F: a half float's step near 1.0 is 2^-11, about 2 texels of a 4096
  atlas, so path A would sample the wrong texel. UNORM16 has an even 1/65535 step.
- P5 shading (compute): path A evaluates the SH in the view direction; path B runs the network.
- P6 tonemap + ImGui (graphics), to the swapchain.

## Status

Done (lego):

- INGP-RFL baseline trained and measured (surface render PSNR 31.18 dB, its own `run.py`).
- Weight export (`tools/export_weights.py`) and the NumPy reference network (`tools/reference.py`).
- Bake P1-P3 (`app --bake`) and path A; path B (`shaders/common/network.glsl`, checked stage by
  stage against NumPy with `tools/check_network.py`).
- Anti-aliasing for path A: 2x2 supersampling (`--ssaa 2`, UI "anti-aliasing").
- Evaluation: `python eval/run_all.py --out results/<gpu>` bakes, captures, benchmarks and runs the
  ablations. Results per GPU in [results/](results/README.md).

Open: results of the RTX 4070 SUPER, the 860M again with SSAA; report and slides.
See [docs/PLAN.md](docs/PLAN.md) for the full plan.

## Requirements

- Vulkan SDK **1.4.357.0 or newer**, with `VULKAN_SDK` set and `glslc` included.
  SDK 1.4.350 does not work: vk-bootstrap v1.4.357 fails to compile against its headers.
- A GPU and driver with Vulkan 1.3 (`dynamicRendering`, `synchronization2`).
- CMake 3.24 or newer and a C++20 compiler. Tested with MSVC (VS 2022 Build Tools) on Windows 11.
- Internet on the first configure. CMake downloads the other libraries with FetchContent.

## Build and run

```
cmake -B build
cmake --build build
build/Debug/app.exe          # Windows (multi-config generator)
build/app                    # Linux
```

Release build: `cmake --build build --config Release`.

Debug builds turn on the validation layers and synchronization validation. Messages go to
stderr, and the ImGui window shows how many there were. The count must stay at 0.

`app --smoke` runs 400 frames while resizing the window and switching vsync off, then prints
per-pass GPU ms and the validation message count (non-zero exit if any messages).

Other modes (run from the repository root; they read `data/lego/mesh.ply` and
`data/nerf_synthetic/lego/transforms_test.json`, which are not in the repo):
- `app --mesh-info [mesh.ply]` parses the mesh without a GPU and prints counts and bounding box;
  `python tools/check_mesh_load.py` prints the same numbers from NumPy.
- Path B (the network run live at the rasterised surface point, no bake) needs the exported weights:
  `python tools/export_weights.py data/lego/model.ingp` writes `data/lego/network.{bin,json}`.
  `app --test-network <network.json> <dir>` runs `shaders/common/network.glsl` on a fixture and
  `python tools/check_network.py compare ...` checks every stage against the NumPy reference:
  ```
  python tools/reference.py data/lego/network.json --generate data/lego/reference_10k.npz --trace
  python tools/check_network.py prepare data/lego/network.json data/lego/reference_10k.npz network_out
  build/Debug/app.exe --test-network data/lego/network.json network_out
  python tools/check_network.py compare data/lego/network.json data/lego/reference_10k.npz network_out
  ```
  `check_results.py` on a `--path B` capture also prints its PSNR against the photos and against
  INGP-RFL's own surface renders.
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
  paths A/B. `--path A` needs `data/lego/atlas.bin` and the SH textures from `app --bake`
  (`--atlas`, `--sh-degree`, `--dirs` pick which bake); `--path B` needs `data/lego/network.json`
  (above); `debug` writes the normal view. `--ssaa 2` renders P4 and P5 at 1600x1600 and P6
  averages each 2x2 block in linear light before the tonemap (anti-aliasing; the PNGs stay 800x800).
- `app --benchmark [timings.json] [--frames N] [--warmup N] [--render-size WxH] [--pose I]
  [--pose-cycles N] [--cool-to C] [--cool-timeout S] [--ssaa 1|2]` runs with vsync off and writes per-pass GPU
  times (below): first `--frames` frames (default 1000, after 100 warm-up frames) on a fixed test
  pose (default 0, 1920x1080), then `--pose-cycles` passes over all 200 test poses (default 5, 0 =
  skip), the same two blocks as `tools/bench_ingp_rfl.py`. Before each block it waits until an
  NVIDIA GPU is at most `--cool-to` C (default 70, 0 = do not wait; gives up after
  `--cool-timeout` s) and, while it runs, samples the GPU's clock and temperature once a second
  (`gpu_state`). Use a **Release** build for numbers that go in the report; a Debug run says so in
  the file.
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
  "render_extent": [1920, 1080], "output_extent": [1920, 1080], "ssaa": 1,
  "window_extent": [1280, 720],
  "vsync": false, "present_mode": "IMMEDIATE", "pose": 0,
  "frames": 1000, "warmup_frames": 100,
  "gpu": { "name": "NVIDIA GeForce RTX 3070 Laptop GPU", "driver_name": "NVIDIA",
           "driver_info": "616.56", "driver_version_raw": 2584608768, "vendor_id": 4318,
           "device_id": 9373, "vulkan_api": "1.4.351", "os": "Windows", "build": "Release" },
  "passes": { "P4 gbuffer": { "count": 1000, "mean_ms": 0, "median_ms": 0, "min_ms": 0,
                              "max_ms": 0, "p95_ms": 0 }, "P5 shading": {}, "P6 tonemap+ui": {} },
  "gpu_total": { "...": "same statistics, sum of the passes per frame" },
  "frame_wall_ms": { "...": "same statistics, CPU time between two frames" },
  "all_poses": { "cycles": 5, "poses": 200, "passes": {}, "gpu_total": {}, "frame_wall_ms": {} },
  "cool_to_c": 70.0,
  "gpu_state": { "fixed_pose": { "samples": 2, "sm_clock_mhz": { "min": 1290, "median": 1620, "max": 1620 },
                                 "sm_clock_max_mhz": 2100, "temperature_c": { "min": 58, "max": 61 },
                                 "throttle_reasons_seen": "0x0000000000000005", "pstates": ["P0"] },
                 "all_poses": {} },
  "notes": "..."
}
```
`gpu.driver_info` is the number in the "Our GPUs" table below. Times are GPU timestamps
(`vkCmdWriteTimestamp2`); `p95_ms` is nearest-rank. P6 includes the ImGui overlay. `render_extent`
is what P4 and P5 process, `output_extent` what P6 produces (`render_extent` / `ssaa`). The top-level
`passes` / `gpu_total` / `frame_wall_ms` are for the fixed pose; `all_poses` has the same three
for the frames that cycle over every test pose. `gpu_state` exists for NVIDIA GPUs only (`null`
values otherwise): throttle reasons are NVML's bit mask (`0x1` idle, `0x4` power cap, `0x20`
thermal slowdown); if the median clock is far below the maximum, the timings are not usable.

Controls: WASD move, Q/E down/up, Shift faster, hold the right mouse button to look. The ImGui
window has:
- shading: path (A is enabled when the bake in `data/lego/` is there; B is enabled when
  `data/lego/network.json` is there, "debug" always works), SH degree 0 (diffuse only) / 1 / 2 (path A only), debug view;
- display (P6): exposure in EV, tonemap (clamp / Reinhard), render size (window / 800x800 /
  1920x1080), anti-aliasing (off / 2x2 supersampling: P4 and P5 at twice the size per axis, P6's
  bilinear tap at the shared corner of each 2x2 block averages it). The debug data views (coverage, normal, position, uv) skip exposure, tonemap and
  the sRGB encode, because they are already colours; "hdr ramp" is radiance and goes through
  them;
- camera: test pose, fov.

P6 does the sRGB encode itself because the swapchain format is B8G8R8A8_UNORM (no automatic
encode); the NumPy check above covers that formula.

## Data

`data/` is not in git. Put each scene in `data/<scene>/`: the INGP-RFL snapshot, the extracted
mesh, and later the baked textures. We use only NeRF Synthetic scenes. Do not commit INGP-RFL
source code or trained snapshots.

## Our GPUs

Report every timing with the GPU and driver from this table.

| Who | GPU | Driver | OS | Vulkan SDK |
|---|---|---|---|---|
| Pattharakorn | NVIDIA GeForce RTX 3070 Laptop GPU (8 GB) | 616.56 | Windows 11 | 1.4.357.0 |
| Kantinun | AMD Radeon 860M (iGPU) | 25.20.24.03 | Windows 11 | 1.4.357.0 |
| Thanakrit | TODO (#12) | | | |

## For the team

- [docs/PLAN.md](docs/PLAN.md): the step-by-step plan.
- [docs/AI_USE_LOG.md](docs/AI_USE_LOG.md): every AI-assisted task gets an entry here.
