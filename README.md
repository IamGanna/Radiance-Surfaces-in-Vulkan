# Radiance Surfaces in Vulkan

Real-time Vulkan renderer for scenes trained with Radiance Surfaces (INGP-RFL). See `CLAUDE.md`
for the project plan 


## Requirements
- Vulkan SDK 1.3+ (tested with 1.4.357.0); `VULKAN_SDK` set, `glslc` included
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
