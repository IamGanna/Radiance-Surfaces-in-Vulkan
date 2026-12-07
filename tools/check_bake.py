"""Checks the baker's SH fit (P2) against NumPy.

    python tools/check_bake.py selftest [--dirs N]
    python tools/check_bake.py compare data/lego/sh_2048_d2.bin [--network data/lego/network.json]

`selftest` checks the math P2 uses, without the GPU: real SH up to degree 2 (same order and
constants as shaders/common/sh.glsl), N fixed hemisphere directions, and a least-squares fit of the
9 coefficients. It shows that the plain hemisphere projection is biased (PR #9 review: a constant
1.0 comes back as about 1.25 / 0.88 / 0.58) and that the least-squares fit is exact.

`compare` checks the GPU bake (`app --bake`) on random baked texels: it takes the texel's position
and normal from the bake file, builds the same directions, runs tools/reference.py's network and fits
the SH with numpy.linalg.lstsq, then compares with the coefficients the GPU stored (fp16).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

BAKE_MAGIC = 0x31485352  # "RSH1", src/baker/baker.h


def sh_basis(d):
    """Real SH, degree 0-2, for unit vectors d (..., 3) -> (..., 9)."""
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    return np.stack([
        np.full_like(x, 0.28209479177387814),
        -0.4886025119029199 * y, 0.4886025119029199 * z, -0.4886025119029199 * x,
        1.0925484305920792 * x * y, -1.0925484305920792 * y * z,
        0.31539156525252005 * (3 * z * z - 1), -1.0925484305920792 * x * z,
        0.5462742152960396 * (x * x - y * y)], -1)


def hemisphere_dirs(n):
    """n Fibonacci directions on the hemisphere z >= 0 (z = the normal), equal area each.
    phi = golden angle * k, written as 2 pi fract(k (3 - sqrt 5) / 2) like shaders/bake_sh.comp."""
    k = np.arange(n) + 0.5
    z = 1 - k / n
    r = np.sqrt(1 - z * z)
    phi = 2 * np.pi * np.modf(k * (3 - np.sqrt(5)) / 2)[0]
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], -1)


def frame(n):
    """Rows t, b, n of the orthonormal basis of shaders/bake_sh.comp (Duff et al. 2017)."""
    s = 1.0 if n[2] >= 0 else -1.0
    a = -1 / (s + n[2])
    b = n[0] * n[1] * a
    return np.array([[1 + s * n[0] * n[0] * a, s * b, -s * n[0]], [b, s + n[1] * n[1] * a, -n[1]], n])


def at_cos(c):
    """Unit direction with the given cosine to the normal (z)."""
    return np.array([np.sqrt(1 - c * c), 0.0, c])


def selftest(n):
    d = hemisphere_dirs(n)
    y = sh_basis(d)  # (n, 9)
    ones = np.ones(n)
    cosines = (1.0, 0.5, 0.1)

    # Old way: project as if the samples covered the whole sphere (hemisphere area 2*pi / n each).
    proj = (2 * np.pi / n) * y.T @ ones
    old = [sh_basis(at_cos(c)) @ proj for c in cosines]
    print(f"{n} directions")
    print("  plain projection, constant 1.0 at cos 1.0 / 0.5 / 0.1: " + " / ".join(f"{v:.2f}" for v in old))

    # Least squares: the 9 coefficients that best match the n samples.
    fit = np.linalg.lstsq(y, ones, rcond=None)[0]
    new = [sh_basis(at_cos(c)) @ fit for c in cosines]
    print("  least squares,    constant 1.0 at cos 1.0 / 0.5 / 0.1: " + " / ".join(f"{v:.6f}" for v in new))
    assert np.allclose(new, 1.0, atol=1e-9), "least squares must give a constant back exactly"

    # Any degree-2 SH function is recovered exactly, not only constants.
    rng = np.random.default_rng(2110479)
    true = rng.normal(size=9)
    assert np.allclose(np.linalg.lstsq(y, y @ true, rcond=None)[0], true, atol=1e-9)

    # The fit is the same in any frame: fitting rotated directions and evaluating rotated queries
    # gives the same colors (SH of each degree rotate among themselves). So P2 may fit in world
    # space with directions built from any tangent frame, and path A needs no frame at all.
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    f = rng.uniform(size=n)
    local = sh_basis(hemisphere_dirs(7)) @ np.linalg.lstsq(y, f, rcond=None)[0]
    world = sh_basis(hemisphere_dirs(7) @ q.T) @ np.linalg.lstsq(sh_basis(d @ q.T), f, rcond=None)[0]
    assert np.allclose(local, world, atol=1e-9), "fit must not depend on the frame"

    # frame() is orthonormal with n as its last row, for normals near both poles too.
    for nv in (np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]), rng.normal(size=3)):
        nv = nv / np.linalg.norm(nv)
        m = frame(nv)
        assert np.allclose(m @ m.T, np.eye(3), atol=1e-12) and np.allclose(m[2], nv)

    cond = np.linalg.cond(y.T @ y)
    print(f"  condition number of the 9x9 normal matrix: {cond:.0f} (float32 solve is fine below ~1e5)")
    assert cond < 1e5
    print("  PASS")


def read_bake(path):
    header = np.fromfile(path, "<u4", 4)
    magic, size, degree, dirs = (int(v) for v in header)
    if magic != BAKE_MAGIC:
        raise ValueError(f"{path} is not a bake file")
    n = size * size
    expected = 16 + 7 * n * 8 + n * 16 + n * 8
    if Path(path).stat().st_size != expected:
        raise ValueError(f"{path} has {Path(path).stat().st_size} bytes, expected {expected}")
    sh = np.memmap(path, "<f2", "r", 16, (7, size, size, 4))
    pos = np.memmap(path, "<f4", "r", 16 + 7 * n * 8, (size, size, 4))
    nrm = np.memmap(path, "<f2", "r", 16 + 7 * n * 8 + n * 16, (size, size, 4))
    return size, degree, dirs, sh, pos, nrm


def compare(path, network, count, seed):
    sys.path.insert(0, str(Path(__file__).parent))
    from reference import Network

    size, degree, dirs, sh, pos, nrm = read_bake(path)
    used = (degree + 1) ** 2
    coverage = np.asarray(sh[6, :, :, 3])
    ys, xs = np.nonzero(coverage == 1)
    print(f"{path}: {size}x{size}, degree {degree}, {dirs} directions")
    print(f"  baked {len(ys)} texels ({100 * len(ys) / size**2:.1f}%), "
          f"dilated {np.count_nonzero(coverage == 0.5)}")
    pick = np.random.default_rng(seed).choice(len(ys), count, replace=False)

    local = hemisphere_dirs(dirs)
    positions, outgoing = [], []
    for y, x in zip(ys[pick], xs[pick]):
        n = nrm[y, x, :3].astype(np.float64)
        n = n / np.linalg.norm(n) if n @ n > 1e-12 else np.array([0.0, 0.0, 1.0])  # as bake_sh.comp
        outgoing.append(local @ frame(n))
        positions.append(np.repeat(pos[y, x, None, :3], dirs, 0))
    outgoing = np.concatenate(outgoing)
    # The network takes the camera's viewing direction, which is minus the outgoing direction.
    colors = Network(network).evaluate(np.concatenate(positions), -outgoing)["rgb_linear"]

    coef_err, rad_err, residual, worst = 0.0, 0.0, [], 0.0
    for i, (y, x) in enumerate(zip(ys[pick], xs[pick])):
        rows = slice(i * dirs, (i + 1) * dirs)
        basis = sh_basis(outgoing[rows])[:, :used]
        fit = np.linalg.lstsq(basis, colors[rows].astype(np.float64), rcond=None)[0]  # (used, 3)
        gpu = np.asarray(sh[:, y, x, :]).reshape(28)[:27].reshape(9, 3).astype(np.float64)
        assert np.all(gpu[used:] == 0), "coefficients above the bake's degree must be 0"
        gpu = gpu[:used]
        # Tolerance: the GPU stores fp16 (2 ulp <= 2^-9 of the value) and its network differs from
        # NumPy's by ~2e-5 (tools/check_network.py), which the fit can enlarge a few times.
        diff = np.abs(gpu - fit)
        worst = max(worst, float(np.max(diff / (1e-4 + 2.0**-9 * np.abs(fit)))))
        coef_err = max(coef_err, float(diff.max()))
        rad_err = max(rad_err, float(np.abs(basis @ (gpu - fit)).max()))
        residual.append(np.sqrt(np.mean((basis @ fit - colors[rows]) ** 2)))
    print(f"  {count} texels: max |GPU - NumPy| coefficient {coef_err:.2e}, radiance at the samples "
          f"{rad_err:.2e}, worst / tolerance {worst:.2f}")
    print(f"  fit quality (not a GPU check): RMS of SH fit - network over the samples, "
          f"mean {np.mean(residual):.4f}, max {np.max(residual):.4f} (linear radiance)")
    ok = worst <= 1
    print("  PASS" if ok else "  FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("selftest")
    st.add_argument("--dirs", type=int, default=64, help="number of hemisphere directions")
    cp = sub.add_parser("compare")
    cp.add_argument("bake", type=Path)
    cp.add_argument("--network", type=Path, default=Path("data/lego/network.json"))
    cp.add_argument("--count", type=int, default=100)
    cp.add_argument("--seed", type=int, default=2110479)
    args = ap.parse_args()
    if args.cmd == "selftest":
        selftest(args.dirs)
        return 0
    return 0 if compare(args.bake, args.network, args.count, args.seed) else 1


if __name__ == "__main__":
    sys.exit(main())
