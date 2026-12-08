# NVIDIA GeForce RTX 4070 SUPER (Thanakrit)

Full Lego run: [summary](summary.md) · [JSON](summary.json) ·
[timings](timings.png) · [ablations](ablations.png).

The Vulkan Release build was based on `a17c69c` and ran on Windows 11 Home
(build 26200), driver 610.88, with Vulkan SDK 1.4.363.0. Both paths used the
full 2,724,070-triangle mesh. Timing is at 1920×1080 output with vsync off;
quality uses the same 200 test views as the other GPUs.

Path A's 29.48 dB meets the project's fixed 29.18 dB target, which comes from
INGP-RFL's native 31.18 dB surface score minus 2 dB. With both sets of PNGs
scored by `eval/metrics.py`, the gap to the surface renders is 2.10 dB
(31.57 vs. 29.48 dB).

To reproduce from the repository root after a Release build:

```
python eval/run_all.py --out results/rtx4070super --ingp-ms 49.4466
```

The `--ingp-ms` value is the pose-0 volume median from `tools/bench_ingp_rfl.py`
on the same GPU and driver (1080p, 1 spp, 20 warm-up and 100 timed frames).
INGP-RFL `d5054d5` was built headless in RelWithDebInfo with CUDA 13.0 and
Python 3.11. The baseline check reproduced archived volume and surface renders
for poses 0–2 at 65.8 dB PSNR or higher.

| INGP-RFL mode | Pose 0 median | Pose 0 p95 | All 200 poses mean |
|---|---:|---:|---:|
| Volume | 49.45 ms | 51.42 ms | 64.85 ms |
| Surface | 44.66 ms | 47.35 ms | 59.38 ms |

The 21.1× figure compares INGP-RFL volume wall time at pose 0 with the
Vulkan Path A (2×2 SSAA) mean GPU time for P4–P6. INGP-RFL's wall time
includes readback and Python overhead. A separate readback measurement
was 5.30 ms median and was not subtracted.
