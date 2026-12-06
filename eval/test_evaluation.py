import csv
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from ablations import write_plan
from plots import debug_timings, quality
from run_all import check_inputs, evaluate


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name)
        self.out = self.data / "evaluation" / "lego"
        self.gt = self.data / "nerf_synthetic" / "lego" / "test"
        self.baseline = self.data / "lego" / "ingp_rfl_test"
        self.gt.mkdir(parents=True)
        self.baseline.mkdir(parents=True)
        self.poses = self.gt.parent / "transforms_test.json"
        self.poses.write_text(json.dumps({"frames": [{"file_path": "./test/r_0"}]}))
        Image.new("RGB", (64, 64), "black").save(self.gt / "r_0.png")
        for mode in ("surface_0.50", "volume"):
            Image.new("RGB", (64, 64), "white").save(self.baseline / f"test_0000_{mode}.png")

    def test_report(self):
        evaluate(self.data, "lego", self.out)
        quality(self.out)
        with (self.out / "quality.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["renderer"] for r in rows], ["INGP-RFL surface", "INGP-RFL volume"])
        self.assertEqual([float(r["psnr_db"]) for r in rows], [0, 0])
        with Image.open(self.out / "quality.png") as im:
            im.verify()

    def test_missing_and_misordered_poses(self):
        (self.baseline / "test_0000_volume.png").rename(self.baseline / "test_0001_volume.png")
        with self.assertRaisesRegex(ValueError, "volume views differ"):
            check_inputs(self.data, "lego")
        self.poses.write_text(json.dumps({"frames": [{"file_path": "./test/r_1"}]}))
        with self.assertRaisesRegex(ValueError, "in order"):
            check_inputs(self.data, "lego")

    def test_debug_timing_guard(self):
        (self.data / "debug_timings.json").write_text('{"schema": 1, "path": "A"}')
        with self.assertRaisesRegex(ValueError, "debug run"):
            debug_timings(self.data)

    def test_plan(self):
        plan = self.data / "plan.csv"
        write_plan(plan)
        with plan.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len({tuple(row.values()) for row in rows}), 24)
        self.assertEqual({row["precision"] for row in rows}, {"fp16", "fp32"})
        self.assertEqual({row["directions"] for row in rows}, {"32", "64", "128", "256"})
        self.assertEqual({row["atlas_px"] for row in rows}, {"1024", "2048", "4096"})


if __name__ == "__main__":
    unittest.main()
