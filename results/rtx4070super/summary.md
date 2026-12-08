# Results: NVIDIA GeForce RTX 4070 SUPER, driver 610.88, Release build

## Timing at 1920x1080 output, vsync off (mean ms, fixed pose 0)

With NxN SSAA, P4 and P5 run at N times the size per axis (3840x2160 for 2x2) and P6 averages each NxN block before the tonemap.

| Path | P4 gbuffer | P5 shading | P6 tonemap+ui | total | total, all 200 poses |
|---|---|---|---|---|---|
| path A, 2x2 SSAA | 1.962 | 0.352 | 0.029 | 2.344 | 2.332 |
| path A, no AA | 1.008 | 0.195 | 0.018 | 1.220 | 1.254 |
| path B, no AA | 1.042 | 1.653 | 0.015 | 2.710 | 3.145 |

## Quality over the 200 test views at 800x800 (mean)

| | PSNR vs photos | SSIM vs photos | PSNR vs INGP-RFL | SSIM vs INGP-RFL |
|---|---|---|---|---|
| path A, 2x2 SSAA | 29.48 | 0.9435 | 30.51 | 0.9653 |
| path A, no AA | 28.11 | 0.9339 | 28.64 | 0.9551 |
| path B, no AA | 28.84 | 0.9465 | 29.45 | 0.9713 |
| INGP-RFL surface (8 spp) | 31.57 | 0.9607 | | |

## Path A ablations (path A, 2x2 SSAA)

| Setting | Value | PSNR vs photos | SSIM | P2 bake (ms) |
|---|---|---|---|---|
| sh_degree | 0 | 28.18 | 0.9240 | 1357 |
| sh_degree | 1 | 29.18 | 0.9389 | 1357 |
| sh_degree | 2 | 29.48 | 0.9435 | 1285 |
| directions | 16 | 29.42 | 0.9419 | 329 |
| directions | 32 | 29.47 | 0.9432 | 634 |
| directions | 64 | 29.48 | 0.9435 | 1285 |
| directions | 128 | 29.48 | 0.9435 | 3090 |
| atlas | 2048 | 26.48 | 0.8866 | 344 |
| atlas | 4096 | 29.48 | 0.9435 | 1285 |

## Targets

| Target | Goal | Measured | Met |
|---|---|---|---|
| path A frame time (P4-P6) | <= 8 ms | 2.34 ms | yes |
| path B frame time (P4-P6) | <= 16.6 ms | 2.71 ms | yes |
| speed-up of path A vs INGP-RFL | >= 10x | 21.1x | yes |
| path A PSNR vs photos | >= 29.18 dB | 29.48 dB | yes |
