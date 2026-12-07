"""Check of the files `app` writes for the evaluation (#38, #40, #45).

    build/Debug/app.exe --capture-test-views capture_out --path debug
    build/Debug/app.exe --benchmark bench_out.json --frames 200 --warmup 50
    python tools/check_results.py capture_out bench_out.json

Capture: every test pose has an 800x800 RGB PNG named r_<i>.png, and the rendered silhouette of
each (any non-black pixel; the debug normal view is never black on the surface) matches the alpha
channel of the photo with the same index (IoU), so the index <-> pose pairing is verified, not
just the file count. Needs --path debug: the silhouette test relies on the normal view.
JSON: both files carry GPU name + driver, the benchmark has statistics for P4, P5 and P6 that are
internally consistent, and vsync is off.
"""
import json
import sys
from pathlib import Path

import imageio.v3 as iio
import numpy as np

DATA = Path("data/nerf_synthetic/lego")
SIZE = 800
# The 256 marching-cubes mesh (atlas.bin) gives 0.943-0.97 for the right photo; a render paired with
# the next pose's photo gives 0.905 (pose 0 vs photo 1), so 0.93 still catches a wrong pairing.
MIN_IOU = 0.93
GPU_KEYS = ("name", "driver_name", "driver_info", "driver_version_raw", "vulkan_api", "os", "build")
PASSES = ("P4 gbuffer", "P5 shading", "P6 tonemap+ui")


def check_gpu(gpu, where):
    missing = [k for k in GPU_KEYS if k not in gpu or gpu[k] in ("", None)]
    assert not missing, f"{where}: gpu fields missing or empty: {missing}"
    print(f"{where}: gpu {gpu['name']}, driver {gpu['driver_info']} ({gpu['driver_name']}), "
          f"Vulkan {gpu['vulkan_api']}, {gpu['os']} {gpu['build']}")


def check_capture(out_dir):
    out = Path(out_dir)
    info = json.loads((out / "capture_info.json").read_text())
    check_gpu(info["gpu"], "capture_info.json")
    assert info["path"] in ("debug", "A", "B"), "this check needs a capture made with --path debug, A or B"
    n = len(json.loads((DATA / "transforms_test.json").read_text())["frames"])
    assert info["images"] == n, f"capture_info says {info['images']} images, dataset has {n}"
    worst = 1.0
    for i in range(n):
        f = out / f"r_{i}.png"
        assert f.exists(), f"missing {f}"
        img = iio.imread(f)
        assert img.shape == (SIZE, SIZE, 3) and img.dtype == np.uint8, f"{f}: {img.shape} {img.dtype}"
        mine = (img.max(axis=2) > 0)
        photo = iio.imread(DATA / "test" / f"r_{i}.png")[..., 3] > 127
        iou = (mine & photo).sum() / max((mine | photo).sum(), 1)
        worst = min(worst, iou)
        assert iou >= MIN_IOU, f"r_{i}.png: IoU {iou:.4f} with the photo's alpha < {MIN_IOU}"
    print(f"capture: {n} images {SIZE}x{SIZE} RGB, worst silhouette IoU {worst:.4f} -> PASS")
    if info["path"] in ("A", "B"):
        check_quality(out, n, info["path"])


def psnr(a, b):
    return 10 * np.log10(1.0 / np.mean((a - b) ** 2))


def check_quality(out, n, path):
    """Path A (baked SH) or B (the network) colours the extracted mesh, one sample per pixel. Compares
    with the dataset photos (composited on black, as INGP-RFL's evaluation does) and, if its own
    renders are there, with INGP-RFL's surface renders (data/lego/ingp_rfl_test). The numbers are
    reported; the assertion is only a sanity floor, the project target (within 2 dB of INGP-RFL)
    is judged by the team on the report's numbers."""
    ref_dir = Path("data/lego/ingp_rfl_test")
    mine_gt, ingp_gt, mine_ingp = [], [], []
    for i in range(n):
        mine = iio.imread(out / f"r_{i}.png").astype(np.float64) / 255
        g = iio.imread(DATA / "test" / f"r_{i}.png").astype(np.float64) / 255
        gt = g[..., :3] * g[..., 3:4]
        mine_gt.append(psnr(mine, gt))
        ref = ref_dir / f"test_{i:04d}_surface_0.50.png"
        if ref.exists():
            ingp = iio.imread(ref)[..., :3].astype(np.float64) / 255
            ingp_gt.append(psnr(ingp, gt))
            mine_ingp.append(psnr(mine, ingp))
    msg = f"path {path} vs photos: mean PSNR {np.mean(mine_gt):.2f} dB over {n} poses"
    if ingp_gt:
        msg += (f"; INGP-RFL surface vs photos {np.mean(ingp_gt):.2f} dB (gap {np.mean(ingp_gt) - np.mean(mine_gt):.2f} dB);"
                f" path {path} vs INGP-RFL surface {np.mean(mine_ingp):.2f} dB")
    print(msg)
    assert np.mean(mine_gt) > 25.0, f"path {path} is far from the photos: something is wrong"


def check_bench(path):
    j = json.loads(Path(path).read_text())
    check_gpu(j["gpu"], Path(path).name)
    assert j["vsync"] is False, "benchmark must run with vsync off"
    assert j["present_mode"] in ("IMMEDIATE", "MAILBOX"), f"present mode {j['present_mode']}"
    for name in PASSES:
        s = j["passes"][name]
        assert s["count"] == j["frames"], f"{name}: {s['count']} samples for {j['frames']} frames"
        assert 0 < s["min_ms"] <= s["median_ms"] <= s["p95_ms"] <= s["max_ms"], f"{name}: {s}"
        assert s["min_ms"] <= s["mean_ms"] <= s["max_ms"], f"{name}: {s}"
    ap = j.get("all_poses")
    if ap:  # second block: frames cycling over every test pose
        for name in PASSES:
            s = ap["passes"][name]
            assert s["count"] == ap["cycles"] * ap["poses"], f"all_poses {name}: {s['count']} samples"
            assert 0 < s["min_ms"] <= s["median_ms"] <= s["p95_ms"] <= s["max_ms"], f"all_poses {name}: {s}"
        print(f"all poses: {ap['cycles']} x {ap['poses']} frames, gpu total mean {ap['gpu_total']['mean_ms']:.3f} ms")
    for block, st in (j.get("gpu_state") or {}).items():
        if st is None:
            continue
        assert st["samples"] >= 1 and st["sm_clock_mhz"]["min"] <= st["sm_clock_mhz"]["max"], f"gpu_state {block}"
        print(f"gpu during {block}: SM clock {st['sm_clock_mhz']['min']:.0f}-{st['sm_clock_mhz']['max']:.0f} MHz "
              f"of {st['sm_clock_max_mhz']:.0f}, up to {st['temperature_c']['max']:.0f} C, "
              f"throttle {st['throttle_reasons_seen']}")
    # gpu_total is the per-frame sum, so its mean is the sum of the passes' means
    mean_sum = sum(j["passes"][p]["mean_ms"] for p in PASSES)
    assert abs(j["gpu_total"]["mean_ms"] - mean_sum) < 1e-6 * max(mean_sum, 1), "gpu_total != sum"
    print(f"benchmark: {j['frames']} frames at {j['render_extent']}, vsync off ({j['present_mode']}), "
          f"gpu total mean {j['gpu_total']['mean_ms']:.3f} ms -> PASS")
    if j["gpu"]["build"] != "Release":
        print("note: Debug build, these timings are not for the report")


if __name__ == "__main__":
    check_capture(sys.argv[1])
    check_bench(sys.argv[2])
