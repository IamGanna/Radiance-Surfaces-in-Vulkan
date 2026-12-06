# Image evaluation

Run these commands at the repository root in the project Python environment.
The evaluation dependencies are separate so that weight export needs no PyTorch.
The first LPIPS run downloads the AlexNet weights into the Torch cache.

```powershell
.\.venv\Scripts\python -m pip install -r eval/requirements.txt
.\.venv\Scripts\python -m unittest discover -s eval -v
.\.venv\Scripts\python eval/metrics.py data/nerf_synthetic/lego/test data/lego/ingp_rfl_test --kind surface --out data/evaluation/surface.csv
.\.venv\Scripts\python eval/metrics.py data/nerf_synthetic/lego/test data/lego/ingp_rfl_test --kind volume --out data/evaluation/volume.csv
```

The [Lego mirror](https://huggingface.co/datasets/rishitdagli/nerf-gs-datasets/tree/ba2938ee53ed123b179e1fc1b1adad58ae83c97e/lego)
contains the 200 RGBA test images and transforms. NeRF Synthetic uses the
[Lego model by Heinzelnisse](https://www.blendswap.com/blend/11490) under CC-BY-NC.
Keep its README with the data. Keep datasets, weights and results in ignored `data/`.

## Regenerate available results

```powershell
.\.venv\Scripts\python eval/run_all.py --debug-app build/Debug/app.exe
.\.venv\Scripts\python eval/ablations.py
```

The first command checks all filenames against the pose list, scores both
archived INGP-RFL modes, and writes per-view CSVs, `quality.csv` and
`quality.png` under `data/evaluation/lego/`. The optional `--debug-app`
also runs the existing Lego capture and benchmark commands, checks their
outputs with `tools/check_results.py`, and generates `debug_passes.csv` and
`debug_passes.png`. To regenerate the plots alone, run
`python eval/plots.py data/evaluation/lego`. For additional archived scenes,
omit the app and pass space-separated names to `--scenes`. Each needs
`data/<scene>/ingp_rfl_test` and `data/nerf_synthetic/<scene>`.

The second command writes a 24-row plan to `data/evaluation/ablation_plan.csv`.
It covers every combination of atlas size, directions and precision in #43.
Bake time, memory use and quality need a working baker and precision controls.

### What remains for the report

- Path A at SH degrees 0, 1 and 2 and Path B need working P5 shading and a
  degree selector on the CLI. Debug views can verify pose alignment only.
- Use the same 200 images, background and metric conventions for Path A.
  The archived Lego README compares quality with surface rendering, giving
  a provisional floor of 29.18 dB. If the team chooses volume as the quality
  reference the floor becomes 29.92 dB. Confirm this choice before grading.
- For timing, use repeated 1920×1080 Release measurements with vsync off,
  identical pose, device and driver. Check the 8 ms and 16.6 ms budgets for
  A and B respectively. Compare against the volume baseline for 10× speedup.
  Keep INGP wall time (including readback) distinct from Vulkan GPU time.
  Plot quality against time only when the matching radiance captures exist.

## Pairing and output

By default the folders must have matching PNG names. Use `--kind nerf` for
`r_<i>.png` captures, or `surface` / `volume` for the corresponding
`test_XXXX_surface_0.50.png` / `test_XXXX_volume.png` in a mixed INGP folder.
Depth and normal maps are excluded. Unpaired sets fail. For a deliberate subset
use `--views 104 105` with NeRF names. For quick checks use `--metrics psnr_db ssim`.

Each CSV records both filenames, settings and available capture GPU/driver.
Archived INGP PNGs have no capture sidecar, so their device columns are empty.
The last row is the arithmetic mean of per-image scores. Identical images give
infinite PSNR, including in the mean. The inputs must be same-size 8-bit sRGB
RGB or straight-alpha RGBA PNGs. No resizing or exposure adjustment is applied.

## Color and scores

- Use `--background black` (default) for the renderer and INGP-RFL. White is
  available for transparent inputs or captures already made on white. Changing
  this option cannot recover alpha from opaque pixels. Known black captures
  reject white. Debug normals and unencoded captures are rejected.
- Default `--alpha-space linear` decodes sRGB, blends in linear light, then
  encodes once for scoring. Opaque pixels keep their encoded values. See
  [INGP-RFL image helpers](https://github.com/ziyi-zhang/INGP-RFL/blob/d5054d5916f3fd9bb75199e5e28bff40972fc9e5/scripts/common.py).
  Use `--alpha-space srgb` only to reproduce the earlier image fallback, which
  applies alpha directly to encoded values. Keep conventions separate in reports.
- PSNR uses RGB MSE and unit peak. SSIM averages RGB channels with an 11-pixel
  Gaussian window, sigma 1.5 and population covariance. Higher is better.
- [LPIPS](https://github.com/richzhang/PerceptualSimilarity) uses AlexNet on CPU
  with RGB in [-1, 1]. Use images at least 64 pixels on each side.
  [LDR-FLIP](https://github.com/NVlabs/flip/tree/main/src/python) receives sRGB
  values in [0, 1] at 67 pixels per degree. Lower is better for both distances.
- These scores measure saved, quantized images. Native pre-quantization scores
  and other implementations of SSIM may differ slightly.
