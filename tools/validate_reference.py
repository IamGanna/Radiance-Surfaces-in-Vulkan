"""Independent-oracle sample comparison or CPU mesh-surface image fallback.

Run --help, then samples --help or image --help. Image quality does not prove
the 1e-3 per-point network criterion: visibility, surface extraction and fp16 differ.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from reference import Network, linear_to_srgb


def error_metrics(predicted, expected):
    predicted, expected = np.asarray(predicted, np.float64), np.asarray(expected, np.float64)
    if predicted.shape != expected.shape or predicted.size == 0:
        raise ValueError("Comparison arrays need matching nonempty shapes")
    if not np.all(np.isfinite(predicted)) or not np.all(np.isfinite(expected)):
        raise ValueError("Non-finite comparison values")
    delta = predicted - expected
    mse = float(np.mean(delta**2))
    return {"mae": float(np.mean(np.abs(delta))), "max_abs_error": float(np.max(np.abs(delta))),
            "psnr_db": float(-10*np.log10(mse)) if mse else None}


def read_mesh(path):
    """Read the ASCII triangle PLY profile produced by INGP's mesh exporter."""
    with Path(path).open("rb") as stream:
        if stream.readline().strip() != b"ply":
            raise ValueError("Not a PLY file")
        vertices = faces = None
        properties, in_vertex = [], False
        for line in stream:
            parts = line.decode("ascii").strip().split()
            if parts[:1] == ["format"] and parts[1] != "ascii":
                raise ValueError("Only ASCII PLY is supported")
            if parts[:2] == ["element", "vertex"]:
                vertices, in_vertex = int(parts[2]), True
            elif parts[:2] == ["element", "face"]:
                faces, in_vertex = int(parts[2]), False
            elif parts[:1] == ["property"] and in_vertex:
                properties.append(parts[-1])
            if parts == ["end_header"]:
                break
        if not vertices or not faces or properties[:3] != ["x", "y", "z"]:
            raise ValueError("Expected xyz vertices and triangle faces")
        p = np.loadtxt(stream, max_rows=vertices, usecols=(0, 1, 2), dtype=np.float32)
        triangles = np.loadtxt(stream, max_rows=faces, dtype=np.int32, ndmin=2)
    if triangles.shape[1] != 4 or np.any(triangles[:, 0] != 3):
        raise ValueError("Only triangles are supported")
    indices = triangles[:, 1:]
    if indices.min() < 0 or indices.max() >= len(p):
        raise ValueError("Invalid mesh indices")
    # Mesh export undoes scale/offset but leaves NGP's axis order.
    return p[:, [2, 0, 1]], indices


def rasterize_depth(positions, triangles, camera_to_world, fov, height, width):
    """CPU z-buffer, pixel centers, perspective-correct depth, no backface culling.

    For this bounded-scene fallback all vertices must be in front of the near
    plane; reject crossing geometry rather than silently omit unclipped triangles.
    """
    c2w = np.asarray(camera_to_world, np.float64)
    w2c = np.linalg.inv(c2w)
    pc = positions @ w2c[:3, :3].T + w2c[:3, 3]
    z = -pc[:, 2]
    if np.any(z <= 0.05):
        raise ValueError("Fallback rasterizer requires all vertices beyond near=0.05")
    focal = 0.5 * width / np.tan(0.5 * fov)
    screen = np.stack([focal*pc[:, 0]/z + width/2,
                       -focal*pc[:, 1]/z + height/2], axis=1)
    depth = np.full(height*width, np.inf, np.float64)
    for start in range(0, len(triangles), 4096):
        tri = triangles[start:start+4096]
        xy = screen[tri]
        min_xy = np.maximum(np.ceil(xy.min(axis=1)-0.5).astype(int), [0, 0])
        max_xy = np.minimum(np.floor(xy.max(axis=1)-0.5).astype(int), [width-1, height-1])
        sizes = np.maximum(max_xy-min_xy+1, 0)
        counts = sizes.prod(axis=1)
        if counts.sum() > 20_000_000:
            raise ValueError("Triangle bounding boxes exceed fallback rasterizer memory budget")
        ids = np.repeat(np.arange(len(tri)), counts)
        if not len(ids):
            continue
        local = np.arange(len(ids)) - np.repeat(np.cumsum(counts)-counts, counts)
        u = min_xy[ids, 0] + local % sizes[ids, 0]
        v = min_xy[ids, 1] + local // sizes[ids, 0]
        a, b, c = xy[ids, 0], xy[ids, 1], xy[ids, 2]
        denominator = (b[:, 1]-c[:, 1])*(a[:, 0]-c[:, 0]) + (c[:, 0]-b[:, 0])*(a[:, 1]-c[:, 1])
        good = np.abs(denominator) > 1e-12
        denominator = np.where(good, denominator, 1)
        l0 = ((b[:, 1]-c[:, 1])*(u+0.5-c[:, 0]) + (c[:, 0]-b[:, 0])*(v+0.5-c[:, 1])) / denominator
        l1 = ((c[:, 1]-a[:, 1])*(u+0.5-c[:, 0]) + (a[:, 0]-c[:, 0])*(v+0.5-c[:, 1])) / denominator
        l2 = 1-l0-l1
        good &= (l0 >= -1e-7) & (l1 >= -1e-7) & (l2 >= -1e-7)
        zs = z[tri[ids]]
        hit_depth = 1 / (l0/zs[:, 0] + l1/zs[:, 1] + l2/zs[:, 2])
        np.minimum.at(depth, v[good]*width+u[good], hit_depth[good])
    return depth.reshape(height, width), focal


def validate_image(args, network):
    import imageio.v3 as iio
    transforms = json.loads((args.dataset / "transforms_test.json").read_text())
    frame = transforms["frames"][args.view]
    filename = Path(frame["file_path"])
    if not filename.suffix:
        filename = filename.with_suffix(".png")
    gt = iio.imread(args.dataset / filename).astype(np.float32) / 255
    if gt.ndim != 3 or gt.shape[2] not in (3, 4):
        raise ValueError("Expected RGB/RGBA ground truth")
    # Black-background evaluation in sRGB, matching the supplied baseline.
    target = gt[..., :3] * (gt[..., 3:4] if gt.shape[2] == 4 else 1)
    height, width = target.shape[:2]
    print("Reading mesh and rasterizing surface...", flush=True)
    p, indices = read_mesh(args.mesh)
    c2w = np.asarray(frame["transform_matrix"], np.float64)
    depth, focal = rasterize_depth(p, indices, c2w, transforms["camera_angle_x"], height, width)
    covered = np.isfinite(depth)
    v, u = np.nonzero(covered)
    if not len(v):
        raise ValueError("No covered pixels")
    rays_camera = np.stack([(u+0.5-width/2)/focal, -(v+0.5-height/2)/focal, -np.ones(len(v))], axis=1)
    rays_world = rays_camera @ c2w[:3, :3].T
    points = c2w[:3, 3] + depth[v, u, None] * rays_world
    print(f"Evaluating {len(points):,} surface points...", flush=True)
    result = network.evaluate(points, rays_world)
    rgb = result["rgb"] if network.meta["output"]["network_rgb_space"] == "srgb" else linear_to_srgb(result["rgb"])
    image = np.zeros_like(target)
    image[v, u] = np.clip(rgb, 0, 1)
    out = args.report.parent
    out.mkdir(parents=True, exist_ok=True)
    image_path = out / f"reference_view_{args.view:03d}.png"
    iio.imwrite(image_path, np.rint(image*255).astype(np.uint8))
    report = {"validation": "mesh_surface_image_fallback", "view": args.view,
              "resolution": [width, height], "background": "black", "comparison_space": "srgb",
              "coverage": float(covered.mean()), "surface_samples": len(points),
              "render": str(image_path), "vs_ground_truth": error_metrics(image, target),
              "pointwise_network_accuracy_verified": False}
    if args.baseline:
        baseline = iio.imread(args.baseline).astype(np.float32)[..., :3] / 255
        report["vs_ingp_surface_image"] = error_metrics(image, baseline)
        report["ingp_surface_vs_ground_truth"] = error_metrics(baseline, target)
    return report


def validate_samples(args, network):
    if not np.isfinite(args.mae_threshold) or args.mae_threshold <= 0:
        raise ValueError("mae-threshold must be finite and positive")
    with np.load(args.oracle, allow_pickle=False) as oracle:
        source = str(oracle["oracle_source"].item())
        if not source.strip() or "numpy" in source.lower():
            raise ValueError("Expected an independent oracle_source (not NumPy predictions)")
        if str(oracle["network_sha256"].item()) != network.meta["binary_sha256"]:
            raise ValueError("Oracle belongs to a different exported network")
        if str(oracle["network_rgb_space"].item()) != network.meta["output"]["network_rgb_space"]:
            raise ValueError("Oracle RGB space differs from network.json")
        p, d = oracle["positions"], oracle["directions"]
        expected = oracle["rgb"]
        result = network.evaluate(p, d, trace=True)
        errors = error_metrics(result["rgb"], expected)
        return {"validation": "independent_pointwise_oracle", "oracle_source": source,
                "samples": len(p), "rgb": errors, "mae_threshold": args.mae_threshold,
                "intermediate_errors": {key: error_metrics(result[key], oracle[key])
                                        for key in result if key != "rgb" and key in oracle},
                "minimum_samples": 10000,
                "passed": len(p) >= 10000 and errors["mae"] <= args.mae_threshold}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    modes = ap.add_subparsers(dest="mode", required=True)
    for name in ("samples", "image"):
        parser = modes.add_parser(name)
        parser.add_argument("metadata", type=Path)
        parser.add_argument("--report", type=Path, required=True)
        if name == "samples":
            parser.add_argument("oracle", type=Path, help="Independent INGP/tcnn NPZ; see docs/network_format.md")
            parser.add_argument("--mae-threshold", type=float, default=1e-3)
        else:
            parser.add_argument("--mesh", type=Path, required=True)
            parser.add_argument("--dataset", type=Path, required=True)
            parser.add_argument("--view", type=int, default=0)
            parser.add_argument("--baseline", type=Path)
    args = ap.parse_args()
    try:
        network = Network(args.metadata)
        report = validate_samples(args, network) if args.mode == "samples" else validate_image(args, network)
        report["network_sha256"] = network.meta["binary_sha256"]
        report["training_commit_confirmed"] = network.meta["source"]["training_commit_confirmed"]
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (ValueError, KeyError, OSError, IndexError) as exc:
        ap.exit(1, f"Validation failed: {exc}\n")
    print(json.dumps(report, indent=2))
    if report.get("passed") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
