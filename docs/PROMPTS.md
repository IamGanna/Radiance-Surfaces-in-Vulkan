# Claude Code prompts — Radiance Surfaces in Vulkan

**How to use**
1. Create an empty repo, open it in Claude Code, and save Part 1 as `CLAUDE.md` in the repo root. Claude Code reads it automatically every session, so you never have to re-explain the project.
2. Then paste the prompts in Part 2 one at a time, in order. Start each one in plan mode (Shift+Tab) so you can check the plan before it writes code.
3. Fill in the `[brackets]` first (OS, GPU).

---

## Part 1 — `CLAUDE.md` (save in repo root)

```markdown
# Radiance Surfaces in Vulkan — project context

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
- P4 G-buffer (graphics): depth D32F, UV RG16F, world pos RGBA32F, normal RGBA16F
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
(Vulkan backend with dynamic rendering), xatlas, stb_image_write. Vulkan 1.3 features used:
dynamicRendering, synchronization2. Optional: shaderFloat16 (fallback fp32),
VK_EXT_conservative_rasterization (fallback: extra dilation in P3).
Python 3 (numpy, msgpack, zstandard, imageio, scikit-image, lpips) for tools/ and eval/.
Target platforms: [Windows 11 + Linux]. Our GPUs: [fill in].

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
```

---

## Part 2 — prompts, in order

### Prompt 1 · Repo scaffold + Vulkan skeleton (W1, needed for D1)

```
Read CLAUDE.md. Set up the repo and a minimal Vulkan 1.3 skeleton:

1. CMake project with FetchContent for vk-bootstrap, VMA, volk, GLFW, glm, Dear ImGui.
   Shaders in shaders/ compile to SPIR-V with glslc as a build step (rebuild on change).
2. src/core: instance/device via vk-bootstrap (validation + sync validation in Debug),
   dynamicRendering + synchronization2 enabled, VMA allocator, swapchain with resize,
   2 frames in flight.
3. A frame that runs one compute pass (fills an image with a gradient) then one graphics
   pass (draws a triangle over it), then ImGui.
4. A timestamp query helper: begin/end per named pass, read back without stalling
   (use the previous frame's results), convert with timestampPeriod. Show ms per pass in ImGui.
5. README.md: requirements (Vulkan SDK version, GPU, driver), build and run commands.
6. .gitignore for build/ and data/. docs/AI_USE_LOG.md with the first entry.

Done when: builds with the one command, runs with ZERO validation messages (including sync
validation) while resizing the window, and ImGui shows ms for both passes. Show me the
validation output and the timing numbers at the end.
```

### Prompt 2 · Weight export + NumPy reference (W1–W2)

```
Read CLAUDE.md. I have an INGP-RFL snapshot at data/[scene]/[file].ingp (or .msgpack)
and its mesh at data/[scene]/mesh.ply.

1. Write tools/inspect_snapshot.py that loads the snapshot (it is msgpack, possibly
   zstd-compressed — detect it) and prints the full key tree with shapes/dtypes, and the
   encoding + network config. Run it and show me the output BEFORE writing anything else.
2. From what you find, write tools/export_weights.py → data/[scene]/network.bin + network.json:
   hash-grid params (levels, features per level, log2 table size, base resolution, per-level
   scale, the hash primes), direction encoding, MLP layer sizes, activations, and all weights
   as flat float32 in a documented layout. Watch for tiny-cuda-nn padding of layer widths and
   for which params are the density vs. color network; verify from the data, do not assume.
3. Write tools/reference.py: a NumPy implementation of the full forward pass
   (position → hash-grid features → density MLP → + encoded direction → color MLP → RGB),
   reading network.bin. Include the AABB/scale transform the snapshot uses.
4. Validation: compare reference.py against Instant NGP's own Python bindings (pyngp) on
   10,000 random points/directions if pyngp is available; otherwise render one test view by
   evaluating at mesh-surface points and compare against the dataset image. Report mean
   absolute error.

Do not write any GPU code in this task.
```

### Prompt 3 · Network in a compute shader (W2)

```
Read CLAUDE.md. Port tools/reference.py to GLSL as shaders/common/network.glsl
(hash-grid lookup with trilinear interpolation across levels, MLP layers, direction encoding).

1. Load network.bin into SSBOs (hash tables, MLP weights). Weights go to shared memory per
   workgroup where they fit.
2. A test compute pass (src/network/network_test) that evaluates 10,000 points/directions from
   a file written by reference.py, writes RGB to a buffer, reads it back, and prints max and
   mean absolute error vs. NumPy. Add `--test-network` to the app to run it.
3. fp32 first. Then add an fp16 variant behind a define, only if shaderFloat16 is supported,
   and report its error too.

Done when: mean abs error ≤ 1e-3 for fp32, zero validation errors. If it does not match,
debug layer by layer (dump intermediate activations from both sides) instead of tweaking
constants.
```

### Prompt 4 · Baker P1–P3 (W3)

```
Read CLAUDE.md. Implement the baker in src/baker as `app --bake data/[scene] --atlas 2048 --dirs 128 --sh 2`.

- Load mesh, generate UVs with xatlas (cache result), upload.
- P1: draw the mesh with UV as clip position into atlas-sized posTex/nrmTex. Use
  VK_EXT_conservative_rasterization if available; also write a coverage mask.
- P2: compute, one invocation per covered texel: stratified hemisphere directions around the
  normal, network.glsl for radiance, Monte Carlo projection onto real SH (degree 0–2,
  shaders/common/sh.glsl), write 7 RGBA16F images. Use the same SH basis/normalization as
  sh.glsl's evaluator.
- P3: dilation (2–4 iterations) into uncovered texels to hide seams.
- Save textures (KTX2 or raw + json) and print per-pass timestamps and total bake time.
- Add a CPU check: for 100 random texels, recompute SH projection in NumPy from
  reference.py and compare.
```

### Prompt 5 · Renderer P4–P6 with path A and path B (W3)

```
Read CLAUDE.md. Implement the renderer in src/renderer.

- P4 G-buffer with dynamic rendering: depth D32F, UV RG16F, world pos RGBA32F, normal RGBA16F.
- P5 compute shading with a runtime toggle: path A evaluates the baked SH in the view direction;
  path B calls network.glsl at the world position (same shader include as P2). Output HDR RGBA16F.
- P6 tonemap + ImGui.
- Camera: free-fly, plus "snap to test pose i" that loads camera poses from the NeRF Synthetic
  transforms_test.json and matches its FOV and image size exactly.
- ImGui: path A/B toggle, SH degree 0/1/2, diffuse-only, per-pass ms, vsync off option.
- `--capture-test-views out_dir --path A|B` renders every test pose to PNG for evaluation.

Done when: both paths render, timings show for P4–P6, zero validation errors, and captured
images line up pixel-exactly with the dataset test images.
```

### Prompt 6 · Evaluation scripts (W4)

```
Read CLAUDE.md. Write the evaluation pipeline in eval/.

- metrics.py: PSNR, SSIM, LPIPS (alex), FLIP between two folders of images; per-image CSV
  + mean. Handle alpha/white background the same way NeRF Synthetic does.
- run_all.py: for each scene × {path A at SH 0/1/2, path B, INGP-RFL reference} runs captures
  and metrics, and collects per-pass ms (have the app write timings to JSON).
- ablations.py: atlas 1K/2K/4K, dirs 32/64/128/256, fp16 vs fp32 → bake time, PSNR, memory.
- plots.py: quality vs ms/frame scatter (main result), per-pass timing bars, ablation lines.
  Save as PNG + CSV for the report.
- Record GPU name and driver version in every results file.
```

---

## Tips
- If Claude Code starts a big task without a plan, interrupt and say: "Plan first, then wait for my OK."
- Paste validation errors back verbatim; ask it to explain the cause before fixing.
- Commit after every prompt that ends green. The course grades individual roles from the commit history, so each teammate should run the prompts for their own part.