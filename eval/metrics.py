"""Image quality of one capture (#41).

    python eval/metrics.py capture_A [capture_B ...]

For every capture directory made by `app --capture-test-views`: PSNR and SSIM of each r_<i>.png
against the dataset photo (composited on black, as INGP-RFL's evaluation does) and against INGP-RFL's
own surface render of the same pose (data/lego/ingp_rfl_test, if present). Prints the means and
writes <dir>/metrics.json. LPIPS is not computed: it needs PyTorch, which is not in our dependencies.
"""
import json
import sys
from pathlib import Path

import imageio.v3 as iio
import numpy as np
from skimage.metrics import structural_similarity

DATA = Path("data/nerf_synthetic/lego")
INGP = Path("data/lego/ingp_rfl_test")


def psnr(a, b):
    return float(10 * np.log10(1.0 / np.mean((a - b) ** 2)))


def ssim(a, b):
    return float(structural_similarity(a, b, channel_axis=2, data_range=1.0))


def evaluate(capture):
    capture = Path(capture)
    info = json.loads((capture / "capture_info.json").read_text())
    n = info["images"]
    rows = []
    for i in range(n):
        mine = iio.imread(capture / f"r_{i}.png").astype(np.float64) / 255
        photo = iio.imread(DATA / "test" / f"r_{i}.png").astype(np.float64) / 255
        gt = photo[..., :3] * photo[..., 3:4]
        row = {"pose": i, "psnr_photo": psnr(mine, gt), "ssim_photo": ssim(mine, gt)}
        ref = INGP / f"test_{i:04d}_surface_0.50.png"
        if ref.exists():
            ingp = iio.imread(ref)[..., :3].astype(np.float64) / 255
            row.update(psnr_ingp=psnr(mine, ingp), ssim_ingp=ssim(mine, ingp),
                       ingp_psnr_photo=psnr(ingp, gt), ingp_ssim_photo=ssim(ingp, gt))
        rows.append(row)
    mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "pose"}
    out = {"capture": str(capture), "path": info["path"], "bake": info.get("bake", ""),
           "sh_degree": info.get("sh_degree"), "gpu": info["gpu"]["name"], "images": n,
           "mean": mean, "per_pose": rows}
    (capture / "metrics.json").write_text(json.dumps(out, indent=1))
    line = f"{capture}: path {info['path']}, PSNR {mean['psnr_photo']:.2f} dB, SSIM {mean['ssim_photo']:.4f} vs photos"
    if "psnr_ingp" in mean:
        line += (f"; vs INGP-RFL surface PSNR {mean['psnr_ingp']:.2f} dB, SSIM {mean['ssim_ingp']:.4f}"
                 f" (INGP-RFL vs photos {mean['ingp_psnr_photo']:.2f} dB)")
    print(line)
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for d in sys.argv[1:]:
        evaluate(d)
