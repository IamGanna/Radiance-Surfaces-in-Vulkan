import csv
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

import metrics


class MetricsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ref, self.test = self.root / "ref", self.root / "test"
        self.ref.mkdir()
        self.test.mkdir()
        self.out = self.root / "results.csv"

    def test_known_psnr_ssim(self):
        black = np.zeros((64, 64, 3), np.float32)
        result = metrics.score(black, black + 0.5, ("psnr_db", "ssim"))
        self.assertAlmostEqual(result["psnr_db"], 6.020599913)
        self.assertAlmostEqual(result["ssim"], 0.0001 / (0.25 + 0.0001))

    def test_alpha(self):
        path = self.ref / "a.png"
        Image.new("RGBA", (1, 1), (255, 0, 0, 128)).save(path)
        np.testing.assert_allclose(metrics.load_png(path, "white", "srgb")[0, 0],
                                   [1, 127/255, 127/255], atol=1e-6)
        np.testing.assert_allclose(metrics.load_png(path, "black", "linear")[0, 0],
                                   [0.736647, 0, 0], atol=1e-6)
        Image.new("RGBA", (1, 1), (50, 90, 255, 0)).save(path)
        for bg, value in [("white", 1), ("black", 0)]:
            np.testing.assert_allclose(metrics.load_png(path, bg, "linear"), value, atol=1e-6)

    def test_identical_and_perturbed_all_metrics(self):
        ref = np.random.default_rng(1).random((64, 64, 3), dtype=np.float32)
        same = metrics.score(ref, ref.copy())
        self.assertEqual(same["psnr_db"], math.inf)
        self.assertAlmostEqual(same["ssim"], 1)
        self.assertAlmostEqual(same["lpips"], 0)
        self.assertAlmostEqual(same["flip"], 0, places=5)
        changed = metrics.score(ref, 1 - ref)
        self.assertLess(changed["ssim"], 1)
        for k in ("lpips", "flip"):
            self.assertGreater(changed[k], 0)

    def test_pairing_and_mean(self):
        for i in (10, 2):
            Image.new("RGBA", (64, 64), (0, 0, 0, 255)).save(self.ref / f"r_{i}.png")
            for tag in ("volume", "surface_0.50"):
                Image.new("RGB", (64, 64), (i, i, i)).save(self.test / f"test_{i:04d}_{tag}.png")
        (self.ref / "r_2_depth_0001.png").touch()
        means = metrics.compare(self.ref, self.test, self.out, kind="surface", metrics=["psnr_db"])
        self.assertAlmostEqual(means["psnr_db"], 10*math.log10(255**2/20), places=5)
        with self.out.open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["reference"] for r in rows], ["r_2.png", "r_10.png", "mean"])
        self.assertEqual(rows[0]["candidate"], "test_0002_surface_0.50.png")
        self.assertEqual(float(rows[-1]["psnr_db"]), means["psnr_db"])
        (self.test / "test_0010_volume.png").unlink()
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            metrics.pairs(self.ref, self.test, "volume")
        self.assertEqual(len(metrics.pairs(self.ref, self.test, "volume", [2])), 1)
        with self.assertRaisesRegex(ValueError, "Missing"):
            metrics.pairs(self.ref, self.test, "volume", [10])

    def test_reject_bad_inputs(self):
        with self.assertRaisesRegex(ValueError, "No matching"):
            metrics.pairs(self.ref, self.test)
        a = np.zeros((64, 64, 3), np.float32)
        with self.assertRaises(ValueError):
            metrics.score(a, a[:30])
        with self.assertRaises(ValueError):
            metrics.score(a, a + np.nan)
        info = self.test / "capture_info.json"
        info.write_text(json.dumps({"path": "debug", "srgb_encoded": False}))
        with self.assertRaisesRegex(ValueError, "Debug"):
            metrics.compare(self.ref, self.test, self.out)
        info.write_text(json.dumps({"path": "A", "srgb_encoded": True,
                                    "channels": "RGB, 8 bit; background black"}))
        with self.assertRaisesRegex(ValueError, "black"):
            metrics.compare(self.ref, self.test, self.out, background="white")
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
