"""Silhouette check of the P4 G-buffer against the dataset photos.

`app --check-silhouette <dir>` renders test poses 0, 10 and 100 at 800x800 and writes the
G-buffer coverage (position.w > 0.5) as <dir>/sil_<pose>.pgm. This script computes the IoU of
that mask with the alpha channel (> 0.5) of data/nerf_synthetic/lego/test/r_<pose>.png.

    build/Debug/app.exe --check-silhouette silhouette_out
    python tools/check_silhouette.py silhouette_out

A wrong axis order, camera convention, FOV or projection flip collapses the IoU (the same mesh
with the axes unswapped gave 0.34-0.52 in the earlier NumPy check); a correct pipeline is ~0.97+.
"""
import json
import sys
from pathlib import Path

import imageio.v3 as iio
import numpy as np

POSES = (0, 10, 100)
MIN_IOU = 0.97


def read_pgm(path):
    data = Path(path).read_bytes()
    # "P5\n<w> <h>\n255\n" followed by w*h bytes
    parts = data.split(b"\n", 3)
    assert parts[0] == b"P5" and parts[2] == b"255", f"unexpected PGM header in {path}"
    w, h = map(int, parts[1].split())
    pix = np.frombuffer(parts[3], dtype=np.uint8)
    assert pix.size == w * h, f"{path}: {pix.size} bytes for {w}x{h}"
    return pix.reshape(h, w) > 127


def reproject_error(out_dir, data_dir, pose, size=800):
    """Project every covered pixel's stored world position back through the pose from
    transforms_test.json (NumPy, independent of the C++ camera) and return the largest distance,
    in pixels, to that pixel's centre. A correct position image + camera + projection gives ~0."""
    j = json.loads((Path(data_dir) / "transforms_test.json").read_text())
    c2w = np.array(j["frames"][pose]["transform_matrix"], dtype=np.float64)
    focal = 0.5 * size / np.tan(0.5 * j["camera_angle_x"])
    img = np.fromfile(Path(out_dir) / f"pos_{pose}.f32", dtype=np.float32).reshape(size, size, 4)
    ys, xs = np.nonzero(img[..., 3] > 0.5)
    p = img[ys, xs, :3].astype(np.float64)
    pc = (np.linalg.inv(c2w) @ np.c_[p, np.ones(len(p))].T).T  # camera space, looks down -Z
    u = focal * pc[:, 0] / -pc[:, 2] + size / 2
    v = size / 2 - focal * pc[:, 1] / -pc[:, 2]  # image y points down
    err = np.hypot(u - (xs + 0.5), v - (ys + 0.5))
    return err.max(), np.median(err), len(p)


def main(out_dir, data_dir="data/nerf_synthetic/lego"):
    ok = True
    for pose in POSES:
        e_max, e_med, count = reproject_error(out_dir, data_dir, pose)
        status = "ok" if e_max < 0.05 else "FAIL"
        print(f"pose {pose:3d}: reprojection of {count} position texels: max {e_max:.4f} px, "
              f"median {e_med:.5f} px  {status}")
        ok &= e_max < 0.05
    for pose in POSES:
        mine = read_pgm(Path(out_dir) / f"sil_{pose}.pgm")
        photo = iio.imread(Path(data_dir) / "test" / f"r_{pose}.png")
        assert photo.ndim == 3 and photo.shape[2] == 4, "expected an RGBA test image"
        gt = (photo[..., 3].astype(np.float64) / 255.0) > 0.5
        assert gt.shape == mine.shape, f"size mismatch {gt.shape} vs {mine.shape}"
        inter = np.logical_and(mine, gt).sum()
        union = np.logical_or(mine, gt).sum()
        iou = inter / union
        only_mine = np.logical_and(mine, ~gt).sum()
        only_gt = np.logical_and(~mine, gt).sum()
        status = "ok" if iou >= MIN_IOU else "FAIL"
        print(f"pose {pose:3d}: IoU {iou:.4f}  (mesh only {only_mine} px, photo only {only_gt} px)  {status}")
        ok &= iou >= MIN_IOU
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "silhouette_out")
