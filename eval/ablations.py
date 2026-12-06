"""Write the #43 experiment plan. No baker command or measurements are assumed."""
import argparse
import csv
from itertools import product
from pathlib import Path


def configurations():
    for atlas, directions, precision in product((1024, 2048, 4096), (32, 64, 128, 256),
                                                ("fp16", "fp32")):
        yield dict(atlas_px=atlas, directions=directions, precision=precision)


def write_plan(out):
    rows = list(configurations())
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/evaluation/ablation_plan.csv"))
    write_plan(parser.parse_args().out)
