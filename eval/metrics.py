"""Compare sRGB PNG folders by filename or NeRF test index. See eval/README.md."""
import argparse
import csv
from functools import lru_cache
import json
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

METRICS = ("psnr_db", "ssim", "lpips", "flip")
PATTERNS = {
    "surface": r"test_(\d+)_surface_0\.50",
    "volume": r"test_(\d+)_volume",
    "nerf": r"r_(\d+)",
}


def images(folder, kind="matching"):
    result = {}
    for path in folder.iterdir():
        if path.suffix.lower() != ".png" or not path.is_file():
            continue
        if re.fullmatch(r"r_\d+_(depth|normal)_\d+", path.stem):
            continue
        key = path.name
        if kind != "matching":
            match = re.fullmatch(PATTERNS[kind], path.stem)
            if not match:
                continue
            key = int(match[1])
        if key in result:
            raise ValueError(f"Duplicate view {key} in {folder}")
        result[key] = path
    if not result:
        raise ValueError(f"No {kind} PNGs in {folder}")
    return result


def pairs(reference, candidate, kind="matching", views=None):
    indexed = kind != "matching" or views is not None
    refs = images(reference, "nerf" if indexed else "matching")
    tests = images(candidate, "nerf" if indexed and kind == "matching" else kind)
    if views is None and refs.keys() != tests.keys():
        raise ValueError(f"Unpaired images: {sorted(refs.keys() ^ tests.keys())[:8]}")
    keys = sorted(refs if views is None else views)
    if not keys or len(keys) != len(set(keys)):
        raise ValueError("Specify unique, nonempty views")
    if missing := set(keys) - (refs.keys() & tests.keys()):
        raise ValueError(f"Missing requested views: {sorted(missing)}")
    return [(refs[k], tests[k]) for k in keys]


def load_png(path, background, alpha_space):
    # PNG uses straight alpha. Opaque captures have already gone through P6.
    # Pillow silently converts 16-bit RGB to 8-bit. Check the PNG IHDR first.
    with path.open("rb") as stream:
        if stream.read(25)[24:] != b"\x08":
            raise ValueError(f"Expected an 8-bit PNG: {path}")
    with Image.open(path) as im:
        if im.mode not in ("RGB", "RGBA") or im.format != "PNG" or "transparency" in im.info:
            raise ValueError(f"Expected an RGB or RGBA PNG: {path}")
        pixels = np.asarray(im, dtype=np.float32) / 255
    if pixels.shape[2] == 3 or np.all(pixels[..., 3] == 1):
        return np.ascontiguousarray(pixels[..., :3])
    rgb, alpha = pixels[..., :3], pixels[..., 3:4]
    if alpha_space == "linear":
        rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    rgb = rgb * alpha + (1 - alpha) * float(background == "white")
    if alpha_space == "linear":
        rgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
        rgb = np.where(alpha == 1, pixels[..., :3], rgb)
    return np.ascontiguousarray(rgb.clip(0, 1))


@lru_cache(maxsize=1)
def alexnet():
    import lpips
    return lpips.LPIPS(net="alex", verbose=False).eval()


def score(ref, test, metrics=METRICS):
    if ref.shape != test.shape or ref.ndim != 3 or ref.shape[2] != 3 or not ref.size:
        raise ValueError(f"Expected matching HxWx3 images: {ref.shape}, {test.shape}")
    for image in (ref, test):
        if not (0 <= image.min() and image.max() <= 1):
            raise ValueError("Expected finite RGB in [0,1]")
    result = {}
    if "psnr_db" in metrics:
        mse = np.mean((ref.astype(np.float64) - test) ** 2)
        result["psnr_db"] = -10 * math.log10(mse) if mse else math.inf
    if "ssim" in metrics:
        result["ssim"] = float(structural_similarity(
            ref, test, channel_axis=-1, data_range=1, gaussian_weights=True,
            sigma=1.5, use_sample_covariance=False))
    if "lpips" in metrics:
        import torch
        if min(ref.shape[:2]) < 64:
            raise ValueError("Use at least 64x64 pixels for AlexNet LPIPS")
        with torch.inference_mode():
            inputs = [torch.from_numpy(x).permute(2, 0, 1)[None].float() * 2 - 1
                      for x in (ref, test)]
            result["lpips"] = alexnet()(*inputs).item()
    if "flip" in metrics:
        import flip_evaluator
        _, mean, _ = flip_evaluator.evaluate(
            ref, test, "LDR", inputsRGB=True, applyMagma=False, parameters={"ppd": 67.0})
        result["flip"] = float(mean)
    if any(not math.isfinite(v) for k, v in result.items() if k != "psnr_db"):
        raise ValueError("Non-finite metric result")
    return result


def compare(reference, candidate, out, *, kind="matching", views=None,
            background="black", alpha_space="linear", metrics=METRICS):
    if out.suffix.lower() != ".csv":
        raise ValueError("Output must be a .csv file")
    if not metrics or not set(metrics) <= set(METRICS):
        raise ValueError("Choose at least one supported metric")
    if background not in ("black", "white") or alpha_space not in ("linear", "srgb"):
        raise ValueError("Unknown background or alpha space")
    capture = candidate / "capture_info.json"
    info = json.loads(capture.read_text(encoding="utf-8")) if capture.exists() else {}
    if info and (info["path"] == "debug" or not info["srgb_encoded"]):
        raise ValueError("Debug or unencoded captures cannot be used for radiance quality")
    if background == "white" and (kind in ("volume", "surface") or
                                   "background black" in info.get("channels", "")):
        raise ValueError("Cannot change an opaque black capture to white")
    files = pairs(reference, candidate, kind, views)
    if info and views is None and info["images"] != len(files):
        raise ValueError("Image count differs from capture_info.json")
    gpu = info.get("gpu", {})
    meta = dict(background=background, alpha_space=alpha_space, kind=kind,
                gpu=gpu.get("name", ""), driver=gpu.get("driver_info", ""))
    rows = []
    for ref, test in files:
        a, b = (load_png(p, background, alpha_space) for p in (ref, test))
        if info and list(b.shape[1::-1]) != info["size"]:
            raise ValueError(f"Image size differs from capture_info.json: {test}")
        rows.append(dict(reference=ref.name, candidate=test.name, **meta, **score(a, b, metrics)))
    means = {k: math.fsum(row[k] for row in rows) / len(rows) for k in metrics}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow(dict(reference="mean", candidate="", **meta, **means))
    return means


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="CSV including a final mean row")
    parser.add_argument("--kind", choices=["matching", *PATTERNS], default="matching")
    parser.add_argument("--views", type=int, nargs="+", help="Explicit subset of NeRF indices")
    parser.add_argument("--background", choices=["black", "white"], default="black")
    parser.add_argument("--alpha-space", choices=["linear", "srgb"], default="linear")
    parser.add_argument("--metrics", choices=METRICS, nargs="+", default=METRICS)
    args = parser.parse_args()
    try:
        print(compare(**vars(args)))
    except (ValueError, OSError, KeyError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
