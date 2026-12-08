# Results: AMD Radeon(TM)  860M Graphics, driver 25.20.24.03 (LLPC), Release build

## Timing at 1920x1080 output, vsync off (mean ms, fixed pose 0)

With NxN SSAA, P4 and P5 run at N times the size per axis (3840x2160 for 2x2) and P6 averages each NxN block before the tonemap.

| Path | P4 gbuffer | P5 shading | P6 tonemap+ui | total | total, all 200 poses |
|---|---|---|---|---|---|
| path A, 2x2 SSAA | 15.072 | 4.079 | 0.727 | 19.878 | 22.027 |
| path A, no AA | 5.380 | 1.903 | 0.331 | 7.615 | 9.170 |
| path B, no AA | 5.393 | 19.619 | 0.393 | 25.406 | 31.461 |

## Quality over the 200 test views at 800x800 (mean)

| | PSNR vs photos | SSIM vs photos | PSNR vs INGP-RFL | SSIM vs INGP-RFL |
|---|---|---|---|---|
| path A, 2x2 SSAA | 29.48 | 0.9435 | 30.51 | 0.9653 |
| path A, no AA | 28.11 | 0.9339 | 28.64 | 0.9552 |
| path B, no AA | 28.84 | 0.9465 | 29.45 | 0.9713 |
| INGP-RFL surface (8 spp) | 31.57 | 0.9607 | | |

## Path A ablations (path A, 2x2 SSAA)

| Setting | Value | PSNR vs photos | SSIM | P2 bake (ms) |
|---|---|---|---|---|
| sh_degree | 0 | 28.18 | 0.9240 | 16071 |
| sh_degree | 1 | 29.18 | 0.9389 | 16055 |
| sh_degree | 2 | 29.48 | 0.9435 | 16027 |
| directions | 16 | 29.42 | 0.9419 | 4105 |
| directions | 32 | 29.47 | 0.9432 | 8083 |
| directions | 64 | 29.48 | 0.9435 | 16027 |
| directions | 128 | 29.48 | 0.9435 | 32143 |
| atlas | 2048 | 26.48 | 0.8866 | 3751 |
| atlas | 4096 | 29.48 | 0.9435 | 16027 |

## Targets

| Target | Goal | Measured | Met |
|---|---|---|---|
| path A frame time (P4-P6) | <= 8 ms | 19.88 ms | no |
| path B frame time (P4-P6) | <= 16.6 ms | 25.41 ms | no |
| speed-up of path A vs INGP-RFL | >= 10x | needs --ingp-ms (same GPU) | - |
| path A PSNR vs photos | >= 29.18 dB | 29.48 dB | yes |
