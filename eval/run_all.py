"""Regenerate available INGP-RFL results. Optional debug captures are QA only."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

from metrics import compare, images

ROOT = Path(__file__).resolve().parents[1]


def check_inputs(data, scene):
    dataset = data / "nerf_synthetic" / scene
    baseline = data / scene / "ingp_rfl_test"
    frames = json.loads((dataset / "transforms_test.json").read_text())["frames"]
    if not frames or any(Path(f["file_path"]).stem != f"r_{i}" for i, f in enumerate(frames)):
        raise ValueError(f"{scene}: transforms must list r_0 through r_N in order")
    expected = set(range(len(frames)))
    for folder, kind in [(dataset / "test", "nerf"), (baseline, "surface"), (baseline, "volume")]:
        actual = images(folder, kind)
        if actual.keys() != expected:
            raise ValueError(f"{scene}: {kind} views differ from poses: "
                             f"{sorted(expected ^ actual.keys())[:8]}")
    return dataset / "test", baseline, len(frames)


def evaluate(data, scene, out):
    gt, baseline, count = check_inputs(data, scene)
    rows = []
    for kind in ("surface", "volume"):
        print(f"{scene}: scoring {count} {kind} views", flush=True)
        means = compare(gt, baseline, out / f"{kind}.csv", kind=kind)
        rows.append(dict(scene=scene, renderer=f"INGP-RFL {kind}", views=count,
                         background="black", alpha_space="linear", **means))
    with (out / "quality.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # The team's Lego README uses surface quality. Speed uses volume rendering.
    print(f"{scene}: provisional Path A floor vs surface {rows[0]['psnr_db'] - 2:.3f} dB")
    print("A/B quality, speedup and ablations pending renderer and baker support.")


def debug_qa(app, out):
    capture, timings = out / "debug_capture", out / "debug_timings.json"
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([app, "--capture-test-views", capture, "--path", "debug"],
                   cwd=ROOT, check=True)
    subprocess.run([app, "--benchmark", timings, "--frames", "200", "--warmup", "50",
                    "--render-size", "1920x1080", "--pose", "0", "--path", "debug"],
                   cwd=ROOT, check=True)
    subprocess.run([sys.executable, "tools/check_results.py", capture, timings],
                   cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="+", default=["lego"])
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "data/evaluation")
    parser.add_argument("--debug-app", type=Path, help="Also run the existing Lego debug checks")
    args = parser.parse_args()
    if args.debug_app and (args.scenes != ["lego"] or args.data.resolve() != ROOT / "data"):
        parser.error("The current debug app reads only the repository's data/lego scene")
    for scene in args.scenes:
        if Path(scene).name != scene or scene in ("", ".", ".."):
            parser.error("Use one directory name per scene")
        out = args.out.resolve() / scene
        evaluate(args.data, scene, out)
        if args.debug_app:
            debug_qa(args.debug_app.resolve(), out)
        subprocess.run([sys.executable, ROOT / "eval/plots.py", out], check=True)


if __name__ == "__main__":
    main()
