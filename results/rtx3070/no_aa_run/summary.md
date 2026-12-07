# Results: NVIDIA GeForce RTX 3070 Laptop GPU, driver 616.56, Release build

## Timing at 1920x1080, vsync off (mean ms, fixed pose 0)

| Path | P4 gbuffer | P5 shading | P6 tonemap+ui | total | total, all 200 poses |
|---|---|---|---|---|---|
| A | 1.944 | 0.192 | 0.032 | 2.169 | 2.205 |
| B | 1.695 | 4.192 | 0.031 | 5.918 | 7.742 |

## Quality over the 200 test views (mean)

| | PSNR vs photos | SSIM vs photos | PSNR vs INGP-RFL | SSIM vs INGP-RFL |
|---|---|---|---|---|
| path A | 28.12 | 0.9341 | 28.65 | 0.9553 |
| path B | 28.84 | 0.9465 | 29.45 | 0.9713 |
| INGP-RFL surface | 31.57 | 0.9607 | | |

## Path A ablations

| Setting | Value | PSNR vs photos | SSIM | P2 bake (ms) |
|---|---|---|---|---|
| sh_degree | 0 | 27.18 | 0.9150 | 2435 |
| sh_degree | 1 | 27.91 | 0.9295 | 2427 |
| sh_degree | 2 | 28.12 | 0.9341 | 2483 |
| directions | 16 | 28.06 | 0.9320 | 617 |
| directions | 32 | 28.10 | 0.9336 | 1229 |
| directions | 64 | 28.12 | 0.9341 | 2483 |
| directions | 128 | 28.12 | 0.9341 | 5006 |
| atlas | 2048 | 24.40 | 0.8623 | 600 |
| atlas | 4096 | 28.12 | 0.9341 | 2483 |

## Targets

| Target | Goal | Measured | Met |
|---|---|---|---|
| path A frame time (P4-P6) | <= 8 ms | 2.17 ms | yes |
| path B frame time (P4-P6) | <= 16.6 ms | 5.92 ms | yes |
| speed-up of path A vs INGP-RFL | >= 10x | 48.1x | yes |
| path A PSNR vs photos | >= 29.18 dB | 28.12 dB | no |
