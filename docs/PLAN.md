# Project plan

This is the whole project as steps, in the order to do them. Each step points to its GitHub
issues. Issue #7 holds the same list. Tick a box when its check passes, not when the code is
written.

Pass names (P1 to P6) are explained in `README.md`, under "How it works".

## How to do every task

1. Ask the agent for a short plan: what it will change, which files, and why.
2. Read the plan and approve it.
3. The agent writes the code.
4. Build and run a debug build. The validation messages must be 0. (Validation layers are
   Vulkan's error checker.)
5. Check the result against the Python reference. "Looks right" does not count.
6. Add an entry to `docs/AI_USE_LOG.md`.
7. You commit, open a PR, and a teammate reviews it.

## Suggested split

| Area | Steps | Owner |
|---|---|---|
| Weights + network | 1, 2, then path B in step 4 | Kantinun (suggested) |
| Baker | 3 | Pattharakorn (suggested, has the INGP-RFL setup) |
| Renderer | 4 (P4, P6, camera, ImGui) | Thanakrit (suggested) |
| Evaluation + report | 5, 6 | everyone |

Steps 1 and 2 block everything else. The renderer work (P4, P6, camera) can start right away
with dummy textures.

## Step 0: Get ready

- [x] Merge PR #48 (GPU table + RTX 3070 skeleton check).
- [ ] Build and run `app --smoke` on every teammate's GPU. Post the GPU, driver and timings in
      #12 and fill the "Our GPUs" table in `README.md` (#13). Done: RTX 3070 (Pattharakorn).
      Left: AMD 860M (Kantinun), Thanakrit's GPU.
- [ ] Build and run on Linux (#11).
- [ ] Give every issue from #16 to #47 an owner on GitHub.

## Step 1: Export the weights, NumPy version of the network (#16-#19)

- [x] Run `tools/inspect_snapshot.py` on the lego snapshot and read the real weight layout.
- [x] `tools/export_weights.py` (#16): snapshot to `network.bin` (raw weights) and
      `network.json` (where each part starts and how big it is). PR #53.
- [x] `tools/reference.py` (#17): run the network in NumPy. The input is a 3D point and a view
      direction. The output is a color. It has three parts:
  - the hash grid: a lookup table that turns a 3D point into features;
  - the MLP: a small neural network that turns those features into numbers;
  - the direction encoding: turns the view direction into numbers the MLP can use.
- [ ] Check (#18): run 10,000 points through `reference.py` and through pyngp (INGP-RFL's own
      Python module). They must match. Not done as written: pyngp has no point query. PR #53
      checked whole images instead (views 104/105, 30.80/30.52 dB), see docs/network_format.md.
- [x] AI_USE_LOG entry (#19).

## Step 2: Run the network on the GPU (#20-#24)

- [x] `shaders/common/network.glsl` (#20): the same math as `reference.py`, in a shader. Write
      it once. The baker (P2) and path B both use it. PR #55.
- [x] Load `network.bin` into SSBOs (#21). An SSBO is a GPU buffer a shader can read. PR #55.
- [x] `app --test-network` (#22): run the same 10,000 points on the GPU and compare them with
      `reference.py`. PR #55: PASS on RTX 3070 and AMD 860M, RGB max abs error 1.9e-5.
- [ ] Optional: fp16 version behind a define (#23). fp16 means half-precision numbers: faster,
      less exact. Skip it unless there is time left.
- [x] AI_USE_LOG entry (#24).

## Step 3: Baker, P1-P3 (#25-#32)

The baker runs once per scene. It stores color in textures.

- [x] Export the mesh again from INGP-RFL at marching-cubes resolution 256. The current mesh
      (resolution 512) has 2.7 million triangles, too many for xatlas. This avoids adding a mesh
      decimation library.
- [x] Load the mesh, make UVs with xatlas, cache them, upload (#25). UVs tell each triangle
      where it sits on the texture. xatlas is in the planned stack but not in CMake yet: agree as
      a team before adding it.
- [x] P1 UV-space raster (#26): draw the mesh with its UVs as positions. This gives the 3D
      position and normal of every texel (one pixel of a texture).
- [x] `shaders/common/sh.glsl` (#27). SH (spherical harmonics) store "color as a function of
      direction" in a few numbers. Degree 2 uses 9 numbers per color channel, 27 in total.
- [x] P2 field eval + SH projection (#28): for each texel, run many view directions through
      `network.glsl` and turn the colors into SH numbers. Fix the hemisphere bias from the
      PR #9 review: a constant color 1.0 comes back as 1.25 / 0.88 / 0.58 depending on the
      angle. A least-squares fit is one way.
- [x] P3 seam dilation (#29): copy colors into the empty texels around each UV piece, so seams
      do not show.
- [x] Save the SH textures and print P1-P3 GPU timings (#30).
- [x] Check 100 texels against a NumPy version of the same math (#31).
      Done. The 256 mesh turned out too coarse: path B on it scores 23.2 dB instead of 28.8
      (path A 23.1, so the bake was fine). We use the 512 mesh (mesh.ply) after all: xatlas
      finishes when the faces are split on an 8x8x8 grid (97 s; whole mesh: > 30 min); 220,905
      charts, cached in data/lego/atlas.bin. `app --bake [--atlas 4096] [--dirs 64] [--degree 2]`.
      On the AMD 860M at 4096: P1 16 ms, P2 16 s, P3 85 ms, 0 validation messages (Debug).
      Least-squares fit in world axes. `tools/check_bake.py compare`: PASS (worst 0.52 of the
      fp16 tolerance; on the 256 mesh also for degrees 0 and 1).
- [ ] AI_USE_LOG entry (#32).

## Step 4: Renderer, P4-P6 (#33-#39)

The renderer runs every frame.

- [x] P4 G-buffer (#33): screen-sized images with depth, UV, position and normal per pixel.
- [x] P5 shading (#34):
  - path A: read the SH textures and get the color for the view direction (needs the baker).
    `shaders/shade_a.comp`: 28.11 dB vs the photos, P5 1.7 ms at 1080p on the AMD 860M,
    0 validation messages for all 200 test views (Debug). Both paths draw the atlas mesh.
  - path B: run `network.glsl` once per pixel. Done in PR #55: 28.84 dB vs the photos,
    P5 about 4 ms at 1080p on the RTX 3070 (same 28.84 dB on the atlas mesh).
- [x] P6 tonemap + ImGui (#35). Tonemapping turns computed colors into colors the screen can
      show. ImGui is the debug menu.
- [x] Camera (#36): free-fly, plus a button that jumps to each NeRF test camera.
- [x] ImGui controls (#37): switch path A / path B, show ms per pass.
- [x] `--capture-test-views` (#38): save a PNG for every test camera.
- [x] AI_USE_LOG entry (#39).

Done when both paths render the test views with 0 validation messages and every pass has a GPU
timestamp.

## Step 5: Measure and compare (#40-#47)

- [x] Per-pass GPU timings to JSON, vsync off (#40), with the GPU name and driver (#45).
- [x] Measure INGP-RFL's own ms per frame. The "10x faster" target needs it.
      `tools/bench_ingp_rfl.py`, RTX 3070, 1080p, pose 0: about 104 ms (volume), 84 ms (surface).
- [x] `eval/metrics.py` (#41) against the ground-truth photos and the INGP-RFL renders:
  - PSNR: pixel error in dB, higher is better;
  - SSIM: how similar the structure is;
  - LPIPS: how similar the images look to people. Not done: it needs PyTorch (not in our
    dependencies). Ask the team before adding it.

  FLIP needs a package that is not in the stack. Ask before adding it, or skip it.
- [x] `eval/run_all.py` (#42): one command runs everything. Writes results/summary.md,
      summary.json, timings.png, ablations.png. Done on the AMD 860M; run it again on the
      RTX 3070 with `--ingp-ms 104` for the speed-up target.
- [x] Ablations (#43): change one setting at a time (SH degree 0/1/2, number of P2
      directions, texture size) and measure again. SH degree 27.17 / 27.90 / 28.11 dB;
      directions 16-128: 28.05-28.11 dB; atlas 2048: 24.42 dB, 4096: 28.11 dB.
- [x] Plots (#44).
- [x] Check the targets (#46). AMD 860M: path A 7.41 ms (met), path B 25.75 ms (not met;
      the 3070 does about 5.4 ms), path A 28.11 dB (not met, 1.07 dB short; path B itself is
      28.84). Speed-up needs the 3070 run.
      RTX 3070 with 2x2 SSAA for path A: all four met (path A 3.60 ms, 29.48 dB, 28.9x faster
      than INGP-RFL; path B 5.72 ms), see results/rtx3070/summary.md.

  | Target | Goal |
  |---|---|
  | Path A time at 1080p | 8 ms or less |
  | Path B time at 1080p | 16.6 ms or less |
  | Speed vs INGP-RFL | at least 10x faster |
  | Path A quality | PSNR at least 29.18 dB (INGP-RFL surface render: 31.18 dB) |

- [ ] AI_USE_LOG entry (#47).

## Step 6: Report and Q&A

- [ ] Write the report: method, per-pass timing tables, quality tables, ablation plots, GPU list.
- [ ] Check that `docs/AI_USE_LOG.md` has an entry for every task.
- [ ] Prepare for the Q&A. Everyone should be able to explain the barriers and image layouts in
      the code. A barrier makes the GPU wait until one pass is done before the next pass reads
      its output.

## If time runs short

Drop these first. None of them are course rules:

- fp16 variant (#23)
- FLIP metric
- conservative rasterization (use extra dilation in P3 instead)
- most ablations: keep only the SH-degree sweep

Never drop: 0 validation errors, per-pass timestamps, checks against NumPy, the AI use log.
