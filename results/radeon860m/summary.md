# Results: AMD Radeon(TM)  860M Graphics, driver 25.20.24.03 (LLPC), Release build

## Timing at 1920x1080, vsync off (mean ms, fixed pose 0)

| Path | P4 gbuffer | P5 shading | P6 tonemap+ui | total | total, all 200 poses |
|---|---|---|---|---|---|
| A | 5.369 | 1.695 | 0.342 | 7.406 | 8.869 |
| B | 5.418 | 19.939 | 0.388 | 25.745 | 32.341 |

## Quality over the 200 test views (mean)

| | PSNR vs photos | SSIM vs photos | PSNR vs INGP-RFL | SSIM vs INGP-RFL |
|---|---|---|---|---|
| path A | 28.11 | 0.9339 | 28.64 | 0.9552 |
| path B | 28.84 | 0.9465 | 29.45 | 0.9713 |
| INGP-RFL surface | 31.57 | 0.9607 | | |

## Path A ablations

| Setting | Value | PSNR vs photos | SSIM | P2 bake (ms) |
|---|---|---|---|---|
| sh_degree | 0 | 27.17 | 0.9148 | 16071 |
| sh_degree | 1 | 27.90 | 0.9293 | 16055 |
| sh_degree | 2 | 28.11 | 0.9339 | 16027 |
| directions | 16 | 28.05 | 0.9319 | 4105 |
| directions | 32 | 28.10 | 0.9335 | 8083 |
| directions | 64 | 28.11 | 0.9339 | 16027 |
| directions | 128 | 28.11 | 0.9340 | 32143 |
| atlas | 2048 | 24.42 | 0.8623 | 3751 |
| atlas | 4096 | 28.11 | 0.9339 | 16027 |

## Targets

| Target | Goal | Measured | Met |
|---|---|---|---|
| path A frame time (P4-P6) | <= 8 ms | 7.41 ms | yes |
| path B frame time (P4-P6) | <= 16.6 ms | 25.75 ms | no |
| speed-up of path A vs INGP-RFL | >= 10x | needs --ingp-ms (same GPU) | - |
| path A PSNR vs photos | >= 29.18 dB | 28.11 dB | no |
