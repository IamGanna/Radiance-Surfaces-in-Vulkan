"""Checks network.glsl (the GPU) against tools/reference.py (NumPy), stage by stage.

    python tools/check_network.py prepare data/lego/network.json data/lego/reference_10k.npz <dir>
    build/Debug/app.exe --test-network data/lego/network.json <dir>
    python tools/check_network.py compare data/lego/network.json data/lego/reference_10k.npz <dir>

`prepare` writes <dir>/inputs.bin (N x 8 float32: position, 0, direction, 0). The NPZ must come from
`reference.py --generate ... --trace` so it holds the intermediate stages. `compare` reads
<dir>/gpu_out.bin (N x 72 float32, layout in shaders/network_test.comp), recomputes everything with
NumPy from the same inputs, and fails if the final colour or any stage differs by more than the
tolerance. Both sides are float32; what is left is the order of summation and fma contraction.
It also fails if inputs.bin was not prepared from this NPZ, or if the NPZ's colours no longer match
reference.py (a stale fixture).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reference import Network  # noqa: E402  (also checks network.bin's SHA-256)

STRIDE = 72
# (name, column range in gpu_out.bin, NumPy key)
STAGES = [
    ("rgb (sigmoid)", slice(0, 3), "rgb"),
    ("rgb_linear", slice(3, 6), "rgb_linear"),
    ("density_raw", slice(6, 7), "density_raw"),
    ("density MLP output", slice(8, 24), "density_mlp_1"),
    ("hash grid encoding", slice(24, 56), "encoded_positions"),
    ("direction SH", slice(56, 72), "encoded_directions"),
]
RGB_MAX_ABS = 1e-4   # the issue's target is a mean of 1e-3; float32 on both sides should do far better
STAGE_MAX_ABS = 2e-3  # the MLP output grows with its inputs (|x| up to a few 10), so a bit looser


def prepare(args):
    z = np.load(args.npz, allow_pickle=False)
    n = len(z["positions"])
    buf = np.zeros((n, 8), np.float32)
    buf[:, 0:3], buf[:, 4:7] = z["positions"], z["directions"]
    args.dir.mkdir(parents=True, exist_ok=True)
    (args.dir / "inputs.bin").write_bytes(buf.tobytes())
    print(f"wrote {args.dir / 'inputs.bin'}: {n} samples")
    return 0


def compare(args):
    net = Network(args.network)  # raises on a corrupt network.bin
    z = np.load(args.npz, allow_pickle=False)
    if str(z["network_sha256"]) != net.meta["binary_sha256"]:
        print("FAIL: the fixture was made with a different network.bin")
        return 1
    raw = np.fromfile(args.dir / "gpu_out.bin", dtype=np.float32)
    if raw.size % STRIDE:
        print("FAIL: gpu_out.bin is not N x 72 float32")
        return 1
    gpu = raw.reshape(-1, STRIDE)
    p = np.fromfile(args.dir / "inputs.bin", dtype=np.float32).reshape(-1, 8)
    if len(gpu) != len(p):
        print("FAIL: inputs.bin and gpu_out.bin disagree on the sample count")
        return 1
    # inputs.bin must be the one `prepare` wrote from this NPZ, else the fixture check below compares
    # different points (an old <dir> left over from another fixture).
    if (len(p) != len(z["positions"])
            or not np.array_equal(p[:, 0:3], z["positions"].astype(np.float32))
            or not np.array_equal(p[:, 4:7], z["directions"].astype(np.float32))):
        print("FAIL: inputs.bin was not prepared from this NPZ (run `prepare` again)")
        return 1
    # The reference is evaluated again on exactly the inputs the GPU saw (not only read from the NPZ).
    ref = net.evaluate(p[:, 0:3], p[:, 4:7], trace=True)
    ok = bool(np.all(np.isfinite(gpu)))
    if not ok:
        print("FAIL: non-finite GPU output")
    print(f"{len(gpu)} samples, GPU vs NumPy (float32 both):")
    for name, cols, key in STAGES:
        g, r = gpu[:, cols], ref[key].reshape(len(gpu), -1)
        err = np.abs(g - r)
        limit = RGB_MAX_ABS if key.startswith("rgb") else STAGE_MAX_ABS
        passed = err.max() <= limit
        ok &= bool(passed)
        print(f"  {name:20s} mean abs {err.mean():.2e}  max abs {err.max():.2e}  (limit {limit:.0e})  "
              f"{'ok' if passed else 'FAIL'}")
    # The NPZ must match the recomputed reference too: a fixture made by an older reference.py (or
    # with other settings) fails here instead of passing unnoticed. Same inputs, same code, so only
    # rounding is allowed.
    drift = float(np.abs(ref["rgb"] - z["rgb"].reshape(ref["rgb"].shape)).max())
    drift_ok = drift <= RGB_MAX_ABS
    ok &= drift_ok
    print(f"  {'fixture vs NumPy now':20s} max abs {drift:.2e}  (limit {RGB_MAX_ABS:.0e})  "
          f"{'ok' if drift_ok else 'FAIL (stale fixture: regenerate it with reference.py --trace)'}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("prepare", "compare"):
        sp = sub.add_parser(name)
        sp.add_argument("network", type=Path)
        sp.add_argument("npz", type=Path)
        sp.add_argument("dir", type=Path)
    args = ap.parse_args()
    return prepare(args) if args.cmd == "prepare" else compare(args)


if __name__ == "__main__":
    sys.exit(main())
