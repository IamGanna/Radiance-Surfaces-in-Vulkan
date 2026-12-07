# Results: NVIDIA GeForce RTX 3070 Laptop GPU, driver 616.56, Release build

## Timing at 1920x1080 output, vsync off (mean ms, fixed pose 0)

With NxN SSAA, P4 and P5 run at N times the size per axis (3840x2160 for 2x2) and P6 averages each NxN block before the tonemap.

| Path | P4 gbuffer | P5 shading | P6 tonemap+ui | total | total, all 200 poses |
|---|---|---|---|---|---|
| path A, 2x2 SSAA | 3.078 | 0.461 | 0.060 | 3.599 | 3.495 |
| path A, no AA | 1.480 | 0.147 | 0.030 | 1.657 | 1.801 |
| path B, no AA | 1.470 | 4.223 | 0.030 | 5.723 | 7.870 |

## Quality over the 200 test views at 800x800 (mean)

| | PSNR vs photos | SSIM vs photos | PSNR vs INGP-RFL | SSIM vs INGP-RFL |
|---|---|---|---|---|
| path A, 2x2 SSAA | 29.48 | 0.9435 | 30.51 | 0.9653 |
| path A, no AA | 28.12 | 0.9341 | 28.65 | 0.9553 |
| path B, no AA | 28.84 | 0.9465 | 29.45 | 0.9713 |
| INGP-RFL surface (8 spp) | 31.57 | 0.9607 | | |

## Path A ablations (path A, 2x2 SSAA)

| Setting | Value | PSNR vs photos | SSIM | P2 bake (ms) |
|---|---|---|---|---|
| sh_degree | 0 | 28.18 | 0.9240 | 2435 |
| sh_degree | 1 | 29.18 | 0.9389 | 2427 |
| sh_degree | 2 | 29.48 | 0.9435 | 2483 |
| directions | 16 | 29.42 | 0.9419 | 617 |
| directions | 32 | 29.47 | 0.9432 | 1229 |
| directions | 64 | 29.48 | 0.9435 | 2483 |
| directions | 128 | 29.48 | 0.9436 | 5006 |
| atlas | 2048 | 26.49 | 0.8868 | 600 |
| atlas | 4096 | 29.48 | 0.9435 | 2483 |

## Targets

| Target | Goal | Measured | Met |
|---|---|---|---|
| path A frame time (P4-P6) | <= 8 ms | 3.60 ms | yes |
| path B frame time (P4-P6) | <= 16.6 ms | 5.72 ms | yes |
| speed-up of path A vs INGP-RFL | >= 10x | 28.9x | yes |
| path A PSNR vs photos | >= 29.18 dB | 29.48 dB | yes |
