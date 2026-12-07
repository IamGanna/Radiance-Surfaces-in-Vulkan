"""One command for the whole evaluation (#42), the ablations (#43), the plots (#44) and the target
check (#46). Run from the repository root after a Release build:

    python eval/run_all.py [--app build/Release/app.exe] [--out results/<gpu>] [--quick] [--ingp-ms 104]
                           [--ssaa-a 2]

1. Bakes what is missing (`app --bake`; the bake log next to each file keeps its P1-P3 times).
2. Captures the 200 test views with path A (2x2 SSAA, `--ssaa 2`), path A without anti-aliasing
   and path B, and scores them (eval/metrics.py).
3. Benchmarks the same three at 1920x1080 output, vsync off (`app --benchmark`).
4. Ablations of path A, one setting at a time from the main setting (atlas 4096, SH degree 2,
   64 directions, same SSAA): SH degree 0/1/2, P2 directions 16/32/64/128, atlas 2048/4096. Each is
   its own bake.
5. Writes <out>/summary.json, <out>/summary.md and the plots <out>/timings.png, <out>/ablations.png.

--ingp-ms is INGP-RFL's own frame time on the same GPU (tools/bench_ingp_rfl.py, NVIDIA only);
without it the speed-up target is left open. --quick shortens the benchmarks (not for the report).
Captures go to <out>/captures/ (large, gitignored).
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics  # noqa: E402

MAIN = {"atlas": 4096, "degree": 2, "dirs": 64}
ABLATIONS = {
    "sh_degree": ("degree", [0, 1, 2]),
    "directions": ("dirs", [16, 32, 64, 128]),
    "atlas": ("atlas", [2048, 4096]),
}
PASSES = ("P4 gbuffer", "P5 shading", "P6 tonemap+ui")
TARGETS = {"path_a_ms": 8.0, "path_b_ms": 16.6, "speedup": 10.0, "path_a_psnr": 29.18}
# Reference palette (dataviz skill): categorical slots 1-3, text inks, recessive grid.
SERIES = ["#257de0", "#f47230", "#00b894"]
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"


def bake_file(c):
    return Path(f"data/lego/sh_{c['atlas']}_d{c['degree']}" + ("" if c["dirs"] == 64 else f"_n{c['dirs']}") + ".bin")


def bake_args(c):
    return ["--atlas", str(c["atlas"]), "--sh-degree", str(c["degree"]), "--dirs", str(c["dirs"])]


def run(cmd):
    print(">", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"failed with exit code {r.returncode}:\n{r.stdout}\n{r.stderr}")
    return r.stdout


def bake(app, c):
    """Bakes c unless its file and log exist; returns the P1-P3 times (ms) from the log."""
    f = bake_file(c)
    log = f.with_suffix(".log")
    if not (f.exists() and log.exists()):
        log.write_text(run([app, "--bake", "--atlas", str(c["atlas"]), "--degree", str(c["degree"]),
                            "--dirs", str(c["dirs"])]))
    return {k: float(v) for k, v in re.findall(r"^(P[123] .*?)\s+([\d.]+) ms\s*$", log.read_text(), re.M)}


def variants(ssaa_a):
    """(key, path, ssaa) of every timed and scored run. "A" is path A as reported (with its
    anti-aliasing); "A_noaa" is the same bake with one sample per pixel, to show what SSAA adds."""
    v = [("A", "A", ssaa_a)]
    if ssaa_a > 1:
        v.append(("A_noaa", "A", 1))
    return v + [("B", "B", 1)]


def label(s, key):
    n = s["ssaa"].get(key, 1)
    name = {"A": "path A", "A_noaa": "path A", "B": "path B"}[key]
    return f"{name}, {n}x{n} SSAA" if n > 1 else f"{name}, no AA"


def capture(app, path, c, out, ssaa=1):
    run([app, "--capture-test-views", str(out), "--path", path, "--ssaa", str(ssaa)] +
        (bake_args(c) if path == "A" else []))
    return metrics.evaluate(out)["mean"]


def bench(app, path, c, out, quick, ssaa=1):
    extra = ["--frames", "200", "--warmup", "20", "--pose-cycles", "1"] if quick else []
    run([app, "--benchmark", str(out), "--path", path, "--ssaa", str(ssaa)] +
        (bake_args(c) if path == "A" else []) + extra)
    j = json.loads(Path(out).read_text())
    return {"gpu": j["gpu"]["name"], "driver": j["gpu"]["driver_info"], "build": j["gpu"]["build"],
            "ssaa": j.get("ssaa", 1), "render_extent": j["render_extent"],
            "passes_ms": {p: j["passes"][p]["mean_ms"] for p in PASSES},
            "total_ms": j["gpu_total"]["mean_ms"],
            "total_all_poses_ms": j["all_poses"]["gpu_total"]["mean_ms"] if j.get("all_poses") else None}


def plot_timings(summary, out):
    paths = [q for q in ("A_noaa", "A", "B") if q in summary["bench"]]
    fig, ax = plt.subplots(figsize=(7, 1.2 + 0.6 * len(paths)))
    rows = list(range(len(paths)))
    left = [0.0] * len(paths)
    for k, p in enumerate(PASSES):
        w = [summary["bench"][q]["passes_ms"][p] for q in paths]
        ax.barh(rows, w, left=left, color=SERIES[k], edgecolor="white", linewidth=2, height=0.5, label=p)
        left = [a + b for a, b in zip(left, w)]
    for i in rows:
        ax.text(left[i] + 0.3, i, f"{left[i]:.2f} ms", va="center", color=INK, fontsize=9,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1}, zorder=3)
    top = len(paths) - 0.55
    for name, key in (("path A target", "path_a_ms"), ("path B target", "path_b_ms")):
        ax.axvline(TARGETS[key], color=INK2, linestyle="--", linewidth=1)
        ax.text(TARGETS[key], top, name, color=INK2, fontsize=8, ha="center")
    ax.set_xlabel("GPU time per frame, 1920x1080 output (ms)", color=INK2)
    ax.set_yticks(rows, [label(summary, q) for q in paths])
    ax.set_ylim(-0.5, len(paths) - 0.3)
    ax.set_xlim(0, max(max(left), TARGETS["path_b_ms"]) * 1.25)
    ax.legend(loc="lower right", frameon=False, fontsize=8, ncol=3)
    style(ax, summary["bench"]["A"]["gpu"])
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_ablations(summary, out):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
    titles = {"sh_degree": "SH degree", "directions": "P2 directions per texel", "atlas": "atlas size (texels)"}
    b = summary["quality"]["B"]["psnr_photo"]
    for ax, (name, rows) in zip(axes, summary["ablations"].items()):
        x = [r["value"] for r in rows]
        y = [r["psnr_photo"] for r in rows]
        ax.plot(x, y, color=SERIES[0], linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=2)
        for xi, yi in zip(x, y):
            ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points", xytext=(0, 8), ha="center",
                        fontsize=8, color=INK)
        ax.axhline(b, color=INK2, linestyle="--", linewidth=1)
        ax.text(x[0], b, f"path B {b:.2f}", color=INK2, fontsize=8, va="bottom")
        ax.set_xticks(x)
        if name == "directions":
            ax.set_xscale("log", base=2)
            ax.set_xticks(x, [str(v) for v in x])
        ax.set_xlabel(titles[name], color=INK2)
        style(ax, None)
    axes[0].set_ylabel("path A PSNR vs photos (dB)", color=INK2)
    fig.suptitle(f"Path A ablations ({label(summary, 'A')}), one setting changed at a time "
                 f"({summary['bench']['A']['gpu']})", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def style(ax, title):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y" if title is None else "x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=INK, fontsize=10, loc="left")


def write_markdown(s, out):
    a = s["bench"]["A"]
    keys = [q for q in ("A", "A_noaa", "B") if q in s["bench"]]
    lines = [f"# Results: {a['gpu']}, driver {a['driver']}, {a['build']} build", "",
             "## Timing at 1920x1080 output, vsync off (mean ms, fixed pose 0)", "",
             "With NxN SSAA, P4 and P5 run at N times the size per axis (3840x2160 for 2x2) and P6 "
             "averages each NxN block before the tonemap.", "",
             "| Path | " + " | ".join(PASSES) + " | total | total, all 200 poses |",
             "|---|" + "---|" * (len(PASSES) + 2)]
    for q in keys:
        r = s["bench"][q]
        allp = f"{r['total_all_poses_ms']:.3f}" if r["total_all_poses_ms"] is not None else "-"
        lines.append(f"| {label(s, q)} | " + " | ".join(f"{r['passes_ms'][p]:.3f}" for p in PASSES) +
                     f" | {r['total_ms']:.3f} | {allp} |")
    lines += ["", "## Quality over the 200 test views at 800x800 (mean)", "",
              "| | PSNR vs photos | SSIM vs photos | PSNR vs INGP-RFL | SSIM vs INGP-RFL |", "|---|---|---|---|---|"]
    for q in keys:
        m = s["quality"][q]
        lines.append(f"| {label(s, q)} | {m['psnr_photo']:.2f} | {m['ssim_photo']:.4f} | "
                     f"{m.get('psnr_ingp', float('nan')):.2f} | {m.get('ssim_ingp', float('nan')):.4f} |")
    m = s["quality"]["A"]
    if "ingp_psnr_photo" in m:
        lines.append(f"| INGP-RFL surface (8 spp) | {m['ingp_psnr_photo']:.2f} | {m['ingp_ssim_photo']:.4f} | | |")
    lines += ["", f"## Path A ablations ({label(s, 'A')})", "",
              "| Setting | Value | PSNR vs photos | SSIM | P2 bake (ms) |", "|---|---|---|---|---|"]
    for name, rows in s["ablations"].items():
        for r in rows:
            p2 = r["bake_ms"].get("P2 field + SH fit")
            p2s = f"{p2:.0f}" if p2 is not None else "-"
            lines.append(f"| {name} | {r['value']} | {r['psnr_photo']:.2f} | {r['ssim_photo']:.4f} | {p2s} |")
    lines += ["", "## Targets", "", "| Target | Goal | Measured | Met |", "|---|---|---|---|"]
    for t in s["targets"]:
        met = "-" if t["met"] is None else ("yes" if t["met"] else "no")
        lines.append(f"| {t['name']} | {t['goal']} | {t['measured']} | {met} |")
    Path(out).write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--app", default="build/Release/app.exe")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--ingp-ms", type=float, help="INGP-RFL frame time on this GPU, ms")
    ap.add_argument("--ssaa-a", type=int, choices=(1, 2), default=2,
                    help="path A supersampling per axis (default 2; 1 = off). Path B always runs at 1: "
                         "2x2 would put it over its 16.6 ms budget")
    args = ap.parse_args()
    args.app = str(Path(args.app).resolve())  # Windows does not search a relative path with "/"
    caps = args.out / "captures"
    caps.mkdir(parents=True, exist_ok=True)

    s = {"main_setting": MAIN, "bake_ms": bake(args.app, MAIN), "ssaa": {}, "quality": {}, "bench": {},
         "ablations": {}}
    for key, path, ssaa in variants(args.ssaa_a):
        s["ssaa"][key] = ssaa
        s["quality"][key] = capture(args.app, path, MAIN, caps / key, ssaa)
        s["bench"][key] = bench(args.app, path, MAIN, args.out / f"bench_{key}.json", args.quick, ssaa)
    for name, (key, values) in ABLATIONS.items():
        rows = []
        for v in values:
            c = dict(MAIN, **{key: v})
            ms = bake(args.app, c)
            m = s["quality"]["A"] if c == MAIN else capture(args.app, "A", c, caps / f"A_{name}_{v}", args.ssaa_a)
            rows.append({"value": v, "bake_ms": ms, "psnr_photo": m["psnr_photo"], "ssim_photo": m["ssim_photo"]})
        s["ablations"][name] = rows

    a_ms, b_ms, a_psnr = s["bench"]["A"]["total_ms"], s["bench"]["B"]["total_ms"], s["quality"]["A"]["psnr_photo"]
    s["targets"] = [
        {"name": "path A frame time (P4-P6)", "goal": "<= 8 ms", "measured": f"{a_ms:.2f} ms", "met": a_ms <= TARGETS["path_a_ms"]},
        {"name": "path B frame time (P4-P6)", "goal": "<= 16.6 ms", "measured": f"{b_ms:.2f} ms", "met": b_ms <= TARGETS["path_b_ms"]},
        {"name": "speed-up of path A vs INGP-RFL", "goal": ">= 10x",
         "measured": f"{args.ingp_ms / a_ms:.1f}x" if args.ingp_ms else "needs --ingp-ms (same GPU)",
         "met": (args.ingp_ms / a_ms >= TARGETS["speedup"]) if args.ingp_ms else None},
        {"name": "path A PSNR vs photos", "goal": ">= 29.18 dB", "measured": f"{a_psnr:.2f} dB", "met": a_psnr >= TARGETS["path_a_psnr"]},
    ]
    (args.out / "summary.json").write_text(json.dumps(s, indent=1))
    write_markdown(s, args.out / "summary.md")
    plot_timings(s, args.out / "timings.png")
    plot_ablations(s, args.out / "ablations.png")
    print((args.out / "summary.md").read_text())
    if args.quick:
        print("--quick: shortened benchmarks, not for the report")


if __name__ == "__main__":
    main()
