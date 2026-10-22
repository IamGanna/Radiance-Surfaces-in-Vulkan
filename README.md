# Radiance Surfaces in Vulkan

Real-time Vulkan renderer for scenes trained with Radiance Surfaces (INGP-RFL). See `CLAUDE.md`
for the project plan and `docs/PROMPTS.md` for the task list.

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
