"""Export the supported INGP-RFL NeRF profile to documented little-endian float32.

Usage: python tools/export_weights.py data/lego/model.ingp
See docs/network_format.md for the supported profile, provenance, and limitations.
"""
import argparse
import hashlib
import json
from pathlib import Path

import msgpack
import numpy as np

from inspect_snapshot import decompress


RFL_REV = "d5054d5916f3fd9bb75199e5e28bff40972fc9e5"
TCNN_REV = "833aa0bb38a1a53bd54a19b5ab42cf330568e691"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def aligned(n, alignment=16):
    return (n + alignment - 1) // alignment * alignment


def describe_layout(snap, rgb_space="srgb"):
    """Derive offsets from configuration, then require an exact parameter count match."""
    state = snap["snapshot"]
    dataset = state["nerf"]["dataset"]
    enc, direction = snap["encoding"], snap["dir_encoding"]
    density, color = snap["network"], snap["rgb_network"]
    require(state.get("mode") == "nerf", "Only NeRF snapshots are supported")
    require(enc.get("otype") == "HashGrid", "Only HashGrid is supported")
    require(not dataset.get("from_mitsuba", False), "Mitsuba coordinates are unsupported")
    require(not dataset.get("is_hdr", False), "HDR activation is unsupported")
    require(dataset.get("n_extra_learnable_dims", 0) == 0 and
            not dataset.get("has_light_dirs", False), "Extra dimensions are unsupported")
    require(color.get("composite_normal") is False, "composite_normal must be false")
    require(enc.get("hash", "CoherentPrime") == "CoherentPrime", "Unsupported hash")
    require(enc.get("interpolation", "Linear") == "Linear", "Only linear interpolation is supported")
    require(not enc.get("stochastic_interpolation", False), "Stochastic interpolation is unsupported")
    require(not enc.get("n_features"), "Use explicit n_levels and n_features_per_level")
    require(direction.get("otype") == "Composite" and
            direction.get("reduction", "Concatenation") == "Concatenation",
            "Expected concatenated direction encoding")
    nested = direction["nested"]
    require(len(nested) == 2 and nested[0].get("otype") == "SphericalHarmonics" and
            nested[0].get("n_dims_to_encode") == 3 and nested[0].get("degree") == 4 and
            nested[1] == {"otype": "Identity"}, "Expected SH degree 4 + zero-width Identity")
    require(set(nested[0]) <= {"otype", "degree", "n_dims_to_encode"}, "Unsupported SH options")
    for cfg in (density, color):
        require(cfg.get("otype") == "FullyFusedMLP", "Only FullyFusedMLP is supported")
        require(cfg.get("activation") == "ReLU" and cfg.get("output_activation") == "None",
                "Expected ReLU hidden layers and unactivated outputs")
        require(cfg.get("n_neurons") in (16, 32, 64, 128) and cfg.get("n_hidden_layers", 0) >= 1,
                "Unsupported FullyFusedMLP dimensions")
    require(rgb_space in ("srgb", "linear"), "Unknown RGB space")
    require(isinstance(density.get("n_output_dims", 16), int) and
            density.get("n_output_dims", 16) > 0, "Invalid density feature width")
    offset_vector = np.asarray(dataset["offset"], dtype=np.float32)
    require(offset_vector.shape == (3,) and np.all(np.isfinite(offset_vector)), "Invalid dataset offset")
    levels, features = int(enc["n_levels"]), int(enc["n_features_per_level"])
    base, log2_size = int(enc["base_resolution"]), int(enc["log2_hashmap_size"])
    require(1 <= levels <= 32 and features in (1, 2, 4, 8) and base > 0 and 0 < log2_size < 31,
            "Invalid grid configuration")
    per_level = np.float32(enc.get("per_level_scale", 0))
    scale_origin = "snapshot"
    if per_level <= 0:
        require(levels > 1, "Single-level grid needs explicit per_level_scale")
        # Testbed::reset_network derives this before constructing tiny-cuda-nn.
        per_level = np.float32(np.exp(np.log(np.float32(
            2048 * dataset["aabb_scale"] / base)) / np.float32(levels - 1)))
        scale_origin = "INGP-RFL reset_network default finest resolution 2048 * aabb_scale"
    require(np.isfinite(per_level) and per_level >= 1, "Invalid per-level scale")
    result = {
        "format": "radiance-network-v1", "dtype": "<f4", "binary": "network.bin",
        "parameter_order": ["density_mlp", "color_mlp", "hash_grid"],
        "source": {"inspected_ingp_rfl_commit": RFL_REV, "inspected_tcnn_commit": TCNN_REV,
                   "training_commit_confirmed": False},
        "transform": {"input_space": "nerf_world", "scale": dataset["scale"],
                      "offset": dataset["offset"], "axis_permutation": [1, 2, 0],
                      "aabb_min": state["aabb"]["min"], "aabb_max": state["aabb"]["max"]},
        "direction_encoding": {"type": "real_sh", "degree": 4, "output_width": 16,
                               "direction": "camera_to_surface", "identity_width": 0},
        "output": {"rgb_activation": "sigmoid", "density_activation": "exp",
                   "network_rgb_space": rgb_space,
                   "rgb_space_provenance": "CLI selection; training flag is not serialized; upstream default is srgb"},
    }
    require(np.isfinite(dataset["scale"]) and dataset["scale"] > 0, "Invalid dataset scale")
    lo, hi = np.array(state["aabb"]["min"]), np.array(state["aabb"]["max"])
    require(lo.shape == hi.shape == (3,) and np.all(np.isfinite([lo, hi])) and np.all(hi > lo),
            "Invalid network AABB")
    offset = 0
    for name, cfg, input_width, output_width in (
        ("density_mlp", density, aligned(levels * features), density.get("n_output_dims", 16)),
        ("color_mlp", color, aligned(aligned(density.get("n_output_dims", 16)) + 16), 3),
    ):
        widths = [input_width] + [cfg["n_neurons"]] * cfg["n_hidden_layers"] + [aligned(output_width)]
        matrices = []
        for i, (cols, rows) in enumerate(zip(widths, widths[1:])):
            count = rows * cols
            matrices.append({"layer": i, "offset_floats": offset, "count": count,
                             "shape": [rows, cols], "layout": "row_major_output_input"})
            offset += count
        result[name] = {"input_width": input_width, "output_width": output_width,
                        "padded_output_width": widths[-1], "hidden_activation": "relu",
                        "output_activation": "none", "bias": False, "matrices": matrices}
    grid = {"offset_floats": offset, "levels": [], "n_levels": levels,
            "features_per_level": features, "base_resolution": base,
            "log2_hashmap_size": log2_size, "per_level_scale": float(per_level),
            "per_level_scale_provenance": scale_origin, "hash": "CoherentPrime",
            "hash_primes": [1, 2654435761, 805459861], "interpolation": "linear",
            "position_offset": 0.5, "layout": "level_vertex_feature"}
    for i in range(levels):
        scale = np.float32(np.exp2(np.float32(i) * np.float32(np.log2(per_level))) *
                             np.float32(base) - np.float32(1))
        resolution = int(np.ceil(scale)) + 1
        vertices = min(aligned(resolution ** 3, 8), 1 << log2_size)
        count = vertices * features
        grid["levels"].append({"level": i, "scale": float(scale), "resolution": resolution,
                               "vertices": vertices, "offset_floats": offset, "count": count})
        offset += count
    result["hash_grid"] = grid
    require(offset == state["n_params"],
            f"Layout accounts for {offset} parameters, snapshot declares {state['n_params']}; refusing export")
    result["n_params"] = offset
    return result


def export(snapshot, output_dir=None, rgb_space="srgb"):
    snapshot = Path(snapshot)
    encoded = snapshot.read_bytes()
    raw, codec = decompress(encoded)
    snap = msgpack.unpackb(raw, raw=False, strict_map_key=False)
    meta = describe_layout(snap, rgb_space)
    state = snap["snapshot"]
    require(state["params_type"] in ("__half", "float"), "Unsupported parameter dtype")
    dtype = "<f2" if state["params_type"] == "__half" else "<f4"
    blob = state["params_binary"]
    require(len(blob) == meta["n_params"] * np.dtype(dtype).itemsize, "Parameter byte count mismatch")
    params = np.frombuffer(blob, dtype=dtype).astype("<f4")
    require(np.all(np.isfinite(params)), "Non-finite network parameters")
    binary = params.tobytes()
    meta["source"].update({"snapshot_sha256": hashlib.sha256(encoded).hexdigest(),
                           "snapshot_compression": codec, "snapshot_dtype": dtype})
    meta["binary_sha256"] = hashlib.sha256(binary).hexdigest()
    out = Path(output_dir) if output_dir else snapshot.parent
    out.mkdir(parents=True, exist_ok=True)
    (out / "network.bin").write_bytes(binary)
    (out / "network.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--rgb-space", choices=("srgb", "linear"), default="srgb",
                    help="Training RGB space, absent in snapshot; upstream default: srgb")
    args = ap.parse_args()
    try:
        meta = export(args.snapshot, args.out, args.rgb_space)
    except (ValueError, KeyError, OSError) as exc:
        ap.exit(1, f"Export failed: {exc}\n")
    print(f"Exported {meta['n_params']:,} float32 parameters ({4 * meta['n_params']:,} bytes)")
    print(f"RGB space: {meta['output']['network_rgb_space']}; confirm training flag before final evaluation")


if __name__ == "__main__":
    main()
