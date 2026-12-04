"""Time INGP-RFL's own renderer on the NeRF Synthetic lego test poses: the baseline of the
"at least 10x faster" target. Run with the Python that built pyngp (3.11 here), not the project venv:

    py -3.11 tools/bench_ingp_rfl.py --out ingp_timings.json

INGP-RFL has two renderers for a trained RFL model, and both are timed:
  volume  ray marching through the density field (what the proposal calls "INGP-RFL's render")
  surface RFL's surface mode: finds the surface along the ray and evaluates the network once

Setup copies scripts/run.py's evaluation (black background, snap to pixel centres, min
transmittance 1e-4, no training, one pose per call). Before timing, the script renders three test
poses with the evaluation's 8 samples per pixel and compares them with the images INGP-RFL's own
`--test_transforms` run wrote, so the timed setup is known to be the one that produced its PSNR.

What the numbers are (they are not the same kind as the app's GPU timestamps):
  Testbed.render() returns a NumPy array, so the wall time contains the device -> host copy of the
  float32 RGBA image and Python overhead. pyngp does not expose CUDA events. The copy is measured
  separately (`d2h_copy_ms`, a torch copy of an array of the same size) so a reader can subtract it;
  nothing is subtracted in `passes`.

Output follows the app's timings.json (schema 1): `gpu`, `passes` (one entry per renderer, a
fixed camera on test pose 0, comparable to `app --benchmark`) plus `all_poses` (one render per test
pose, the cost averaged over views).
"""
import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# pyngp prints its own log lines (CUDA init etc.); stats below are the only thing we compute.
DEFAULT_ROOT = Path(r"E:\INGP-RFL")
REPO = Path(__file__).resolve().parent.parent
MIN_VERIFY_PSNR = 40.0
VERIFY_POSES = (0, 1, 2)


def stats(samples):
    """Same definitions as src/core/results.cpp: nearest-rank p95, median of the sorted samples."""
    v = sorted(samples)
    n = len(v)
    median = v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])
    return {"count": n, "mean_ms": sum(v) / n, "median_ms": median, "min_ms": v[0],
            "max_ms": v[-1], "p95_ms": v[math.ceil(0.95 * n) - 1]}


def linear_to_srgb(x):
    return np.where(x > 0.0031308, 1.055 * np.power(np.maximum(x, 1e-12), 1 / 2.4) - 0.055, 12.92 * x)


def load_pyngp(root):
    # The .pyd needs cudart64_12.dll from the INGP-RFL folder; Windows does not search PATH for it.
    os.add_dll_directory(str(root))
    sys.path.insert(0, str(root / "build"))
    import pyngp as ngp  # noqa
    return ngp


def gpu_info(root):
    q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                       capture_output=True, text=True, check=True).stdout.strip().split(", ")
    return {"name": q[0], "driver_name": "NVIDIA", "driver_info": q[1], "os": platform.system(),
            "build": "INGP-RFL RelWithDebInfo (CUDA 12.8)", "python": platform.python_version()}


def gpu_state():
    """Clock, temperature and throttle reasons right now. A laptop GPU at 90+ C can run at a tenth
    of its clock (reason 0x20 = software thermal slowdown), and then no timing means anything."""
    q = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.max.sm,temperature.gpu,"
                        "power.draw,clocks_throttle_reasons.active,pstate",
                        "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, check=True).stdout.strip().split(", ")
    return {"sm_clock_mhz": float(q[0]), "sm_clock_max_mhz": float(q[1]), "temperature_c": float(q[2]),
            "power_w": float(q[3]), "throttle_reasons": q[4], "pstate": q[5]}


def wait_for_cool(max_temp_c, timeout_s):
    """Waits until the GPU is at most max_temp_c, so a run does not start thermally throttled."""
    t0 = time.time()
    while gpu_state()["temperature_c"] > max_temp_c:
        if time.time() - t0 > timeout_s:
            print(f"warning: GPU still above {max_temp_c} C after {timeout_s} s, timing anyway")
            return
        time.sleep(5)


class Bench:
    def __init__(self, ngp, snapshot, poses, fov_x_deg):
        self.ngp, self.poses, self.fov = ngp, poses, fov_x_deg
        self.tb = ngp.Testbed()
        self.tb.root_dir = str(DEFAULT_ROOT)
        self.tb.load_snapshot(str(snapshot))  # run.py loads the snapshot before choosing the mode
        self.tb.set_train_mode(ngp.TrainMode.RFL)
        self.tb.shall_train = False
        self.tb.background_color = [0.0, 0.0, 0.0, 1.0]  # the evaluation's black background
        self.tb.snap_to_pixel_centers = True
        self.tb.nerf.render_min_transmittance = 1e-4
        self.tb.dynamic_res = False  # a fixed-size render, not the GUI's resolution scaling
        self.tb.fov_axis = 0  # horizontal, like camera_angle_x
        self.tb.fov = fov_x_deg

    def mode(self, surface):
        self.tb.set_surface_rendering(surface)
        assert self.tb.nerf.surface_rendering == surface

    def render(self, pose, w, h, spp):
        self.tb.set_nerf_camera_matrix(np.matrix(self.poses[pose])[:-1, :])
        return self.tb.render(w, h, spp, True)


def verify(bench, ref_dir, modes):
    """Renders poses 0-2 at 800x800 with 8 spp (the evaluation's setting) and compares with the
    PNGs INGP-RFL wrote. The PNG goes through the same unmultiply-alpha + sRGB + 8-bit as
    scripts/common.py write_image, so only the render itself differs."""
    from PIL import Image
    out = {}
    for name, surface in modes:
        bench.mode(surface)
        tag = "surface_0.50" if surface else "volume"
        psnrs = []
        for i in VERIFY_POSES:
            img = np.asarray(bench.render(i, 800, 800, 8), dtype=np.float64)
            rgb, a = img[..., :3], img[..., 3:4]
            rgb = np.divide(rgb, a, out=np.zeros_like(rgb), where=a != 0)
            mine = (np.clip(linear_to_srgb(rgb), 0, 1) * 255 + 0.5).astype(np.uint8).astype(np.float64)
            ref = np.asarray(Image.open(ref_dir / f"test_{i:04d}_{tag}.png"))[..., :3].astype(np.float64)
            mse = np.mean((mine - ref) ** 2)
            psnrs.append(float("inf") if mse == 0 else 10 * math.log10(255.0**2 / mse))
        out[name] = psnrs
        print(f"verify {name}: PSNR vs INGP-RFL's own test images {['%.1f' % p for p in psnrs]} dB")
    return out


def d2h_copy_ms(w, h, repeats=50):
    """Cost of copying a float32 RGBA image of this size from the GPU into fresh host memory."""
    import torch
    if not torch.cuda.is_available():
        return None
    x = torch.empty((h, w, 4), dtype=torch.float32, device="cuda")
    torch.cuda.synchronize()
    t = []
    for _ in range(repeats + 5):
        t0 = time.perf_counter()
        x.cpu()
        torch.cuda.synchronize()
        t.append((time.perf_counter() - t0) * 1e3)
    return stats(t[5:])


def time_renders(bench, pose_sequence, w, h, spp):
    t = []
    for pose in pose_sequence:
        t0 = time.perf_counter()
        bench.render(pose, w, h, spp)
        t.append((time.perf_counter() - t0) * 1e3)
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ingp-root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--snapshot", type=Path, help="default: <root>/out/lego_RFL/lego_RFL/model.ingp")
    ap.add_argument("--transforms", type=Path, default=REPO / "data/nerf_synthetic/lego/transforms_test.json")
    ap.add_argument("--render-size", default="1920x1080")
    ap.add_argument("--frames", type=int, default=100, help="timed renders of the fixed pose 0")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--spp", type=int, default=1, help="samples per pixel (the app shades one per pixel)")
    ap.add_argument("--out", type=Path, default=Path("ingp_timings.json"))
    ap.add_argument("--cool-to", type=float, default=70.0, help="wait until the GPU is this cool (C) before each timed block")
    ap.add_argument("--cool-timeout", type=int, default=300, help="longest wait for that, seconds")
    args = ap.parse_args()

    root = args.ingp_root
    snapshot = args.snapshot or root / "out/lego_RFL/lego_RFL/model.ingp"
    ref_dir = snapshot.parent
    w, h = (int(s) for s in args.render_size.split("x"))
    tj = json.loads(args.transforms.read_text())
    poses = [f["transform_matrix"] for f in tj["frames"]]
    fov_deg = tj["camera_angle_x"] * 180 / math.pi

    ngp = load_pyngp(root)
    bench = Bench(ngp, snapshot, poses, fov_deg)
    modes = [("INGP-RFL volume", False), ("INGP-RFL surface", True)]

    verification = verify(bench, ref_dir, modes)
    bad = {k: v for k, v in verification.items() if min(v) < MIN_VERIFY_PSNR}
    if bad:
        print(f"FAIL: setup does not reproduce INGP-RFL's own images (< {MIN_VERIFY_PSNR} dB): {bad}")
        return 1

    passes, all_poses, states = {}, {}, {}
    for name, surface in modes:
        bench.mode(surface)
        wait_for_cool(args.cool_to, args.cool_timeout)
        time_renders(bench, [0] * args.warmup, w, h, args.spp)  # CUDA init, first-use costs
        before = gpu_state()
        passes[name] = stats(time_renders(bench, [0] * args.frames, w, h, args.spp))
        mid = gpu_state()
        all_poses[name] = stats(time_renders(bench, range(len(poses)), w, h, args.spp))
        states[name] = {"before_pose0": before, "after_pose0": mid, "after_all_poses": gpu_state()}
        clocks = [st["sm_clock_mhz"] for st in states[name].values()]
        print(f"{name}: SM clock {min(clocks):.0f}-{max(clocks):.0f} MHz, "
              f"{max(st['temperature_c'] for st in states[name].values()):.0f} C at most")
        print(f"{name:18s} pose 0: median {passes[name]['median_ms']:8.2f} ms  p95 "
              f"{passes[name]['p95_ms']:8.2f} | {len(poses)} poses: mean {all_poses[name]['mean_ms']:8.2f} ms")
    copy = d2h_copy_ms(w, h)
    if copy:
        print(f"device -> host copy of a {w}x{h} float32 RGBA image: median {copy['median_ms']:.2f} ms")

    out = {"schema": 1, "scene": "lego", "renderer": "INGP-RFL", "snapshot": str(snapshot),
           "render_extent": [w, h], "spp": args.spp, "pose": 0, "frames": args.frames,
           "warmup_frames": args.warmup, "gpu": gpu_info(root), "passes": passes,
           "all_poses": all_poses, "d2h_copy_ms": copy, "gpu_state": states,
           "verification_psnr_db": verification,
           "settings": {"background": "black", "snap_to_pixel_centers": True,
                        "render_min_transmittance": 1e-4, "surface_threshold": 0.5,
                        "dynamic_res": False, "horizontal_fov_deg": fov_deg},
           "notes": "wall-clock time of Testbed.render(), which includes the device -> host copy "
                    "and Python overhead (see d2h_copy_ms); not GPU timestamps. `passes` = fixed "
                    "camera on test pose 0, `all_poses` = one render per test pose."}
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
