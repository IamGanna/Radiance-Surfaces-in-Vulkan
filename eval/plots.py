"""Plot run_all.py outputs without mixing Debug GPU timings with INGP quality."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = [("surface", "#145a86"), ("volume", "#bc4d19")]
LABELS = [("psnr_db", "PSNR (dB)"), ("ssim", "SSIM"),
          ("lpips", "LPIPS (AlexNet)"), ("flip", "LDR-FLIP")]


def quality(folder):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharex=True)
    names = None
    for kind, color in SERIES:
        with (folder / f"{kind}.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) < 2 or rows[-1]["reference"] != "mean":
            raise ValueError(f"Incomplete {kind}.csv")
        rows.pop()
        views = [r["reference"] for r in rows]
        if views != [f"r_{i}.png" for i in range(len(views))] or (
                names is not None and names != views):
            raise ValueError("Expected the same complete, ordered views in both files")
        names = views
        if any((r["kind"], r["background"], r["alpha_space"]) != (kind, "black", "linear")
               for r in rows):
            raise ValueError(f"Inconsistent settings in {kind}.csv")
        for ax, (field, title) in zip(axes.flat, LABELS):
            ax.plot(range(len(rows)), [float(r[field]) for r in rows],
                    color=color, linewidth=1.35, label=kind.capitalize())
            ax.set_title(title, loc="left", fontsize=11, weight="bold")
            ax.grid(axis="y", alpha=0.22)
            ax.spines[["top", "right"]].set_visible(False)
            ax.margins(x=0.01, y=0.1)
    for ax in axes[-1]:
        ax.set_xlabel("Test view")
    fig.suptitle(f"{folder.name.capitalize()}   /   INGP-RFL image quality", x=0.08,
                 ha="left", weight="bold", fontsize=16)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncols=2, frameon=False,
               loc="upper right", bbox_to_anchor=(0.99, 0.99))
    fig.text(0.08, 0.025, f"{len(names)} views on black, linear-light compositing.  "
             "Higher PSNR and SSIM are better. Lower LPIPS and FLIP are better.", fontsize=9)
    fig.tight_layout(rect=(0.015, 0.045, 0.99, 0.95))
    fig.savefig(folder / "quality.png", dpi=160)
    plt.close(fig)


def debug_timings(folder):
    data = json.loads((folder / "debug_timings.json").read_text())
    if data["schema"] != 1 or data["path"] != "debug" or data["vsync"]:
        raise ValueError("Expected a schema-1 debug run with vsync off")
    gpu = data["gpu"]
    rows = []
    for name, stats in data["passes"].items():
        rows.append(dict(scene=data["scene"], path=data["path"], build=gpu["build"],
                         gpu=gpu["name"], driver=gpu["driver_info"], stage=name,
                         **{k: stats[k] for k in ("count", "mean_ms", "median_ms", "p95_ms")}))
    with (folder / "debug_passes.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, ax = plt.subplots(figsize=(8.5, 3.5))
    bars = ax.barh([r["stage"] for r in rows], [r["median_ms"] for r in rows],
                   color="#145a86", height=0.53)
    ax.invert_yaxis()
    ax.margins(x=0.18)
    ax.bar_label(bars, fmt="%.3f", padding=5)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_xlabel("Median GPU time (ms)")
    ax.set_title("Debug view only   /   GPU pass timings", loc="left", weight="bold", pad=16)
    w, h = data["render_extent"]
    fig.text(0.03, 0.04, f"{gpu['name']}   /   {gpu['driver_info']}   /   {gpu['build']} build"
             f"   /   {w}×{h}   /   {data['frames']} frames", fontsize=9)
    fig.tight_layout(rect=(0.01, 0.09, 0.99, 1))
    fig.savefig(folder / "debug_passes.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    quality(args.folder)
    if (args.folder / "debug_timings.json").exists():
        debug_timings(args.folder)
