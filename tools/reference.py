"""CPU NumPy forward pass for radiance-network-v1 exports.

python tools/reference.py data/lego/network.json --generate data/lego/reference_10k.npz
python tools/reference.py data/lego/network.json --inputs samples.npz --out outputs.npz
Input NPZ keys: positions, directions (N x 3, NeRF world, camera-to-surface).
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def srgb_to_linear(rgb):
    rgb = np.asarray(rgb, dtype=np.float32)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((np.maximum(rgb, 0) + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(rgb):
    rgb = np.asarray(rgb, dtype=np.float32)
    return np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * np.maximum(rgb, 0) ** (1 / 2.4) - 0.055)


def direction_sh(d):
    """Orthonormal real SH through l=3 (tiny-cuda-nn degree=4 means 16 terms)."""
    x, y, z = np.asarray(d, dtype=np.float32).T
    x2, y2, z2 = x*x, y*y, z*z
    return np.stack([
        np.full_like(x, 0.28209479177387814),
        -0.48860251190291987*y, 0.48860251190291987*z, -0.48860251190291987*x,
        1.0925484305920792*x*y, -1.0925484305920792*y*z,
        0.94617469575755997*z2 - 0.31539156525251999,
        -1.0925484305920792*x*z, 0.54627421529603959*(x2-y2),
        0.59004358992664352*y*(-3*x2+y2), 2.8906114426405538*x*y*z,
        0.45704579946446572*y*(1-5*z2), 0.3731763325901154*z*(5*z2-3),
        0.45704579946446572*x*(1-5*z2), 1.4453057213202769*z*(x2-y2),
        0.59004358992664352*x*(-x2+3*y2),
    ], axis=1).astype(np.float32)


def grid_indices(coords, resolution, vertices, primes):
    """Match unsigned-32-bit arithmetic, dense x-fastest indexing or CoherentPrime."""
    coords = np.asarray(coords).astype(np.uint32)
    if resolution ** 3 > vertices:
        index = np.bitwise_xor.reduce(coords * np.asarray(primes, dtype=np.uint32), axis=1)
    else:
        strides = np.array([1, resolution, resolution**2], dtype=np.uint32)
        index = np.sum(coords * strides, axis=1, dtype=np.uint32)
    return (index % np.uint32(vertices)).astype(np.int64)


class Network:
    def __init__(self, metadata):
        path = Path(metadata)
        self.meta = json.loads(path.read_text(encoding="utf-8"))
        if self.meta.get("format") != "radiance-network-v1" or self.meta.get("dtype") != "<f4":
            raise ValueError("Unsupported network format")
        binary = (path.parent / self.meta["binary"]).read_bytes()
        if len(binary) != 4 * self.meta["n_params"]:
            raise ValueError("Network binary has the wrong length")
        if hashlib.sha256(binary).hexdigest() != self.meta["binary_sha256"]:
            raise ValueError("Network binary SHA-256 mismatch")
        self.params = np.frombuffer(binary, dtype="<f4")
        if not np.all(np.isfinite(self.params)):
            raise ValueError("Non-finite network parameters")

    def encode_positions(self, positions):
        cfg = self.meta["hash_grid"]
        features = cfg["features_per_level"]
        out = np.zeros((len(positions), self.meta["density_mlp"]["input_width"]), np.float32)
        for level in cfg["levels"]:
            # Float64 product of two float32 values is exact, so this rounds like fmaf.
            scaled = (positions.astype(np.float64) * level["scale"] + 0.5).astype(np.float32)
            base = np.floor(scaled).astype(np.int64)
            fraction = scaled - base.astype(np.float32)
            table = self.params[level["offset_floats"]:level["offset_floats"] + level["count"]].reshape(-1, features)
            value = np.zeros((len(positions), features), np.float32)
            for corner in range(8):
                bits = np.array([(corner >> axis) & 1 for axis in range(3)])
                weight = np.prod(np.where(bits, fraction, 1-fraction), axis=1)
                indices = grid_indices(base + bits, level["resolution"], level["vertices"], cfg["hash_primes"])
                value += weight[:, None] * table[indices]
            start = level["level"] * features
            out[:, start:start + features] = value
        return out

    def mlp(self, x, name, intermediates=None):
        matrices = self.meta[name]["matrices"]
        for i, matrix in enumerate(matrices):
            start = matrix["offset_floats"]
            weights = self.params[start:start + matrix["count"]].reshape(matrix["shape"])
            x = x @ weights.T
            if i + 1 < len(matrices):
                x = np.maximum(x, 0)
            if intermediates is not None:
                intermediates[f"{name}_{i}"] = x.copy()
        return x

    def _forward(self, p, d, trace=False):
        t = self.meta["transform"]
        p = (p * np.float32(t["scale"]) + np.array(t["offset"], np.float32))[:, t["axis_permutation"]]
        lo, hi = np.array(t["aabb_min"], np.float32), np.array(t["aabb_max"], np.float32)
        p = (p - lo) / (hi - lo)
        d = d[:, t["axis_permutation"]]
        # INGP warp_direction followed by SH's inverse warp, including float32 rounding.
        d = ((d + np.float32(1)) * np.float32(0.5)) * np.float32(2) - np.float32(1)
        stages = {} if trace else None
        encoded = self.encode_positions(p)
        density_features = self.mlp(encoded, "density_mlp", stages)
        sh = direction_sh(d)
        x = np.zeros((len(p), self.meta["color_mlp"]["input_width"]), np.float32)
        width = density_features.shape[1]
        x[:, :width], x[:, width:width + 16] = density_features, sh
        logits = self.mlp(x, "color_mlp", stages)[:, :3]
        # Stable sigmoid avoids overflow for logits far from zero.
        exp_neg_abs = np.exp(-np.abs(logits))
        rgb = np.where(logits >= 0, 1 / (1 + exp_neg_abs), exp_neg_abs / (1 + exp_neg_abs))
        rgb_linear = srgb_to_linear(rgb) if self.meta["output"]["network_rgb_space"] == "srgb" else rgb
        result = {"rgb": rgb, "rgb_linear": rgb_linear,
                  "density_raw": density_features[:, 0], "density": np.exp(density_features[:, 0])}
        if trace:
            result.update(stages)
            result.update(encoded_positions=encoded, encoded_directions=sh,
                          rgb_input=x, positions_encoded=p)
        return result

    def evaluate(self, positions, directions, batch_size=4096, trace=False):
        p, d = np.asarray(positions, np.float32), np.asarray(directions, np.float32)
        if p.ndim != 2 or p.shape[1] != 3 or p.shape != d.shape:
            raise ValueError("positions and directions must have matching (N, 3) shapes")
        if len(p) == 0 or batch_size <= 0 or not np.all(np.isfinite(p)) or not np.all(np.isfinite(d)):
            raise ValueError("Need nonempty finite inputs and a positive batch size")
        norms = np.linalg.norm(d, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("Zero viewing direction")
        d = d / norms
        parts = [self._forward(p[i:i+batch_size], d[i:i+batch_size], trace)
                 for i in range(0, len(p), batch_size)]
        return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}

    def random_inputs(self, count=10000, seed=2110479):
        if count <= 0:
            raise ValueError("count must be positive")
        rng = np.random.default_rng(seed)
        t = self.meta["transform"]
        p_ngp = rng.uniform(t["aabb_min"], t["aabb_max"], (count, 3)).astype(np.float32)
        p = (p_ngp[:, np.argsort(t["axis_permutation"])] - np.array(t["offset"], np.float32)) / t["scale"]
        d = rng.normal(size=(count, 3)).astype(np.float32)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return p.astype(np.float32), d


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("metadata", type=Path)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--inputs", type=Path)
    source.add_argument("--generate", type=Path, help="Save reproducible input/output fixtures")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--count", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=2110479)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--trace", action="store_true", help="Also save per-layer activations")
    args = ap.parse_args()
    try:
        network = Network(args.metadata)
        if args.inputs:
            if not args.out:
                raise ValueError("--inputs requires --out")
            with np.load(args.inputs, allow_pickle=False) as inputs:
                p, d = inputs["positions"], inputs["directions"]
        else:
            p, d = network.random_inputs(args.count, args.seed)
        result = network.evaluate(p, d, args.batch_size, args.trace)
        out = args.out or args.generate
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, positions=p, directions=d, **result,
                            network_sha256=network.meta["binary_sha256"],
                            network_rgb_space=network.meta["output"]["network_rgb_space"])
    except (ValueError, KeyError, OSError) as exc:
        ap.exit(1, f"Reference failed: {exc}\n")
    print(f"Evaluated {len(p):,} samples -> {out}")
    print("These are NumPy predictions, not independent INGP validation results.")


if __name__ == "__main__":
    main()
