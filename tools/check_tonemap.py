"""Check of the P6 tonemap pass against a NumPy implementation.

`app --check-tonemap <dir>` renders the known HDR ramp (P5 debug view 4) through P6 at 800x800
for four exposure / tonemap settings and writes the 8-bit RGBA result as <dir>/tone_<k>.rgba.
This script recomputes the same image from the ramp formula in shaders/shade.comp and compares.

    build/Debug/app.exe --check-tonemap tonemap_out
    python tools/check_tonemap.py tonemap_out

The ramp is exact in fp16 (see shade.comp), so the only differences left are the GPU's pow/exp2
precision and rounding to 8 bits: at most 1 level (1/255) is accepted.
"""
import sys
from pathlib import Path

import numpy as np

SIZE = 800
MAX_LEVEL_ERROR = 1
# (exposure in EV, tonemap) -- must match the case table in App::checkTonemap (src/main.cpp).
CASES = [(0.0, "clamp"), (0.0, "reinhard"), (1.0, "clamp"), (-1.0, "reinhard")]


def ramp():
    """Linear HDR ramp: depends on x only, same formula as the shader."""
    t = (np.arange(SIZE, dtype=np.float64) + 0.5) / 1024.0
    row = np.stack([4.0 * t, t, 0.75 - t], axis=-1)  # (SIZE, 3)
    return np.broadcast_to(row[None, :, :], (SIZE, SIZE, 3))


def srgb_encode(c):
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(np.maximum(c, 1e-12), 1 / 2.4) - 0.055)


def reference(ev, mode):
    c = ramp() * 2.0**ev
    if mode == "reinhard":
        c = c / (1.0 + c)
    c = np.clip(c, 0.0, 1.0)
    return np.rint(srgb_encode(c) * 255.0).astype(np.int32)


def main(out_dir):
    ok = True
    for k, (ev, mode) in enumerate(CASES):
        raw = np.fromfile(Path(out_dir) / f"tone_{k}.rgba", dtype=np.uint8)
        assert raw.size == SIZE * SIZE * 4, f"tone_{k}.rgba: {raw.size} bytes"
        img = raw.reshape(SIZE, SIZE, 4).astype(np.int32)
        err = np.abs(img[..., :3] - reference(ev, mode))
        alpha_ok = bool((img[..., 3] == 255).all())
        worst = int(err.max())
        # How many columns are not all-equal to the reference, to see where a mismatch would sit.
        bad = int((err > MAX_LEVEL_ERROR).any(axis=(0, 2)).sum())
        good = worst <= MAX_LEVEL_ERROR and alpha_ok
        ok &= good
        print(f"case {k}: {ev:+.1f} EV {mode:8s} max error {worst} level(s), "
              f"columns over tolerance {bad}, alpha {'ok' if alpha_ok else 'WRONG'} -> "
              f"{'PASS' if good else 'FAIL'}")
    print("tonemap check:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "tonemap_out"))
