"""Check that an INGP mesh lines up with the NeRF Synthetic test cameras.

Projects the mesh vertices into test views and compares the coverage mask with the photo's alpha
channel (IoU). INGP's mesh export undoes scale/offset but not its xyz<-yzx axis cycle, so the mesh
must be read as NeRF world = (z, x, y); the script reports IoU with and without that swap.

Usage: python tools/check_mesh_alignment.py data/lego/mesh.ply <dataset>/lego --views 0 10 100
"""
import argparse
import json
import os
import sys

import imageio.v3 as iio
import numpy as np


def read_ply_positions(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        n = 0
        for raw in f:
            line = raw.decode("ascii", "replace").strip()
            if line.startswith("format") and "ascii" not in line:
                sys.exit(f"{path}: only ASCII PLY is supported (INGP writes ASCII)")
            if line.startswith("element vertex"):
                n = int(line.split()[2])
            if line == "end_header":
                break
        return np.loadtxt(f, max_rows=n, usecols=(0, 1, 2), dtype=np.float64)


def coverage_iou(p_nerf: np.ndarray, frame: dict, fov_x: float, dataset: str) -> float:
    gt = iio.imread(os.path.join(dataset, frame["file_path"] + ".png"))[..., 3] > 127
    h, w = gt.shape
    w2c = np.linalg.inv(np.array(frame["transform_matrix"]))
    pc = p_nerf @ w2c[:3, :3].T + w2c[:3, 3]           # camera looks down -Z, +Y up
    z = -pc[:, 2]
    pc, z = pc[z > 0], z[z > 0]
    f = 0.5 * w / np.tan(0.5 * fov_x)
    u = np.floor(f * pc[:, 0] / z + w / 2).astype(int)
    v = np.floor(-f * pc[:, 1] / z + h / 2).astype(int)
    keep = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    mask = np.zeros((h + 2, w + 2), bool)
    for du in range(3):                                # 3x3 splat closes gaps between vertices
        for dv in range(3):
            mask[v[keep] + dv, u[keep] + du] = True
    mask = mask[1:-1, 1:-1]
    return float((mask & gt).sum() / (mask | gt).sum())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh")
    ap.add_argument("dataset", help="folder with transforms_test.json and test/")
    ap.add_argument("--views", type=int, nargs="+", default=[0, 10, 100])
    args = ap.parse_args()

    with open(os.path.join(args.dataset, "transforms_test.json")) as f:
        transforms = json.load(f)
    p = read_ply_positions(args.mesh)
    print(f"{len(p)} vertices")
    for name, perm in [("as stored (x,y,z)", [0, 1, 2]), ("NeRF = (z,x,y)", [2, 0, 1])]:
        ious = [coverage_iou(p[:, perm], transforms["frames"][i], transforms["camera_angle_x"], args.dataset)
                for i in args.views]
        print(f"{name:18s} " + "  ".join(f"view {i}: IoU {x:.3f}" for i, x in zip(args.views, ious)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
