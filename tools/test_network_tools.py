"""Contract tests: python -m unittest discover -s tools -p test_*.py -v"""
import copy
import gzip
import json
import tempfile
import unittest
import zlib
from pathlib import Path
from types import SimpleNamespace

import msgpack
import numpy as np

from export_weights import describe_layout, export
from inspect_snapshot import decompress
from reference import Network, direction_sh, grid_indices, linear_to_srgb, srgb_to_linear
from validate_reference import error_metrics, rasterize_depth, validate_samples


def fixture():
    # Two tiny grids plus two bias-free 16-wide MLPs. Distinct matrix entries
    # exercise row-major ordering; analytically chosen layers have known outputs.
    snap = {
        "encoding": {"otype": "HashGrid", "n_levels": 2, "n_features_per_level": 1,
                     "base_resolution": 2, "log2_hashmap_size": 3, "per_level_scale": 2},
        "dir_encoding": {"otype": "Composite", "nested": [
            {"otype": "SphericalHarmonics", "n_dims_to_encode": 3, "degree": 4}, {"otype": "Identity"}]},
        "network": {"otype": "FullyFusedMLP", "activation": "ReLU", "output_activation": "None",
                    "n_hidden_layers": 1, "n_neurons": 16},
        "rgb_network": {"otype": "FullyFusedMLP", "activation": "ReLU", "output_activation": "None",
                        "n_hidden_layers": 1, "n_neurons": 16, "composite_normal": False},
        "snapshot": {"mode": "nerf", "n_params": 1296, "params_type": "__half",
                     "aabb": {"min": [0, 0, 0], "max": [1, 1, 1]},
                     "nerf": {"dataset": {"scale": 0.5, "offset": [0.1, 0.2, 0.3], "aabb_scale": 1}}},
    }
    w0 = np.eye(16, dtype=np.float32)
    w1 = np.eye(16, dtype=np.float32)
    c0 = np.zeros((16, 32), np.float32)
    c0[0, 0], c0[1, 16], c0[2, 18] = 2, 3, 1
    c1 = np.zeros((16, 16), np.float32)
    c1[0, 0], c1[1, 1], c1[2, 2] = 0.5, 2, -1
    params = np.concatenate([w0.ravel(), w1.ravel(), c0.ravel(), c1.ravel(),
                             np.arange(8, dtype=np.float32), np.zeros(8, np.float32)])
    snap["snapshot"]["params_binary"] = params.astype("<f2").tobytes()
    return snap


class NetworkToolsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.snapshot = self.root / "fixture.ingp"
        self.snap = fixture()

    def write_network(self, codec=gzip.compress):
        self.snapshot.write_bytes(codec(msgpack.packb(self.snap, use_bin_type=True)))
        export(self.snapshot)
        return Network(self.root / "network.json")

    def test_compression_variants(self):
        import zstandard
        payload = msgpack.packb(self.snap, use_bin_type=True)
        for name, encode in [("none", lambda x: x), ("gzip", gzip.compress),
                             ("zlib", zlib.compress), ("zstd", zstandard.ZstdCompressor().compress)]:
            with self.subTest(codec=name):
                decoded, actual = decompress(encode(payload))
                self.assertEqual((decoded, actual), (payload, name))

    def test_truncated_magic_does_not_index_past_input(self):
        self.assertEqual(decompress(b"x"), (b"x", "none"))

    def test_export_roundtrip_and_exact_count(self):
        network = self.write_network()
        expected = np.frombuffer(self.snap["snapshot"]["params_binary"], "<f2").astype("<f4")
        np.testing.assert_array_equal(network.params, expected)
        self.assertEqual(network.meta["hash_grid"]["offset_floats"], 1280)
        bad = copy.deepcopy(self.snap)
        bad["snapshot"]["n_params"] += 1
        with self.assertRaisesRegex(ValueError, "refusing export"):
            describe_layout(bad)

    def test_reject_unknown_encoding_and_parameter_bytes(self):
        self.snap["snapshot"]["params_binary"] = b"\0\0"
        self.snapshot.write_bytes(msgpack.packb(self.snap, use_bin_type=True))
        with self.assertRaisesRegex(ValueError, "byte count"):
            export(self.snapshot)
        self.snap["rgb_network"]["composite_normal"] = True
        with self.assertRaisesRegex(ValueError, "composite_normal"):
            describe_layout(self.snap)

    def test_corrupt_binary_rejected(self):
        self.write_network()
        path = self.root / "network.bin"
        blob = bytearray(path.read_bytes())
        blob[0] ^= 1
        path.write_bytes(blob)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            Network(self.root / "network.json")

    def test_known_trilinear_values_and_boundary_wrap(self):
        network = self.write_network()
        # table(x,y,z) = x+2y+4z. Half-cell offset puts origin at its average.
        values = network.encode_positions(np.array([[0, 0, 0], [0.25, 0, 0], [1, 1, 1]], np.float32))
        np.testing.assert_allclose(values[:, 0], [3.5, 3.75, 3.5], atol=1e-7)
        np.testing.assert_array_equal(values[:, 1:], 0)

    def test_unsigned_hash_and_dense_order(self):
        coords = np.array([[1, 2, 3], [-1, 0, 1]], dtype=np.int64)
        primes = [1, 2654435761, 805459861]
        expected = [((int(x) & 0xffffffff) ^ ((int(y)*primes[1]) & 0xffffffff) ^
                     ((int(z)*primes[2]) & 0xffffffff)) % 8 for x, y, z in coords]
        np.testing.assert_array_equal(grid_indices(coords, 2048, 8, primes), expected)
        np.testing.assert_array_equal(grid_indices([[1, 0, 1]], 2, 8, primes), [5])

    def test_sh_axes_and_addition_theorem(self):
        axes = np.eye(3, dtype=np.float32)
        sh = direction_sh(axes)
        self.assertAlmostEqual(float(sh[0, 3]), -np.sqrt(3/(4*np.pi)), places=6)
        self.assertAlmostEqual(float(sh[1, 1]), -np.sqrt(3/(4*np.pi)), places=6)
        self.assertAlmostEqual(float(sh[2, 2]), np.sqrt(3/(4*np.pi)), places=6)
        # Addition theorem: each degree l has sum_m Y_lm(d)^2=(2l+1)/(4pi).
        for degree in range(4):
            energy = (sh[:, degree**2:(degree+1)**2]**2).sum(axis=1)
            np.testing.assert_allclose(energy, (2*degree+1)/(4*np.pi), atol=2e-7)

    def test_forward_known_rgb_coordinate_transform_and_batching(self):
        network = self.write_network()
        # NeRF point -> NGP origin; NeRF +X direction -> NGP +Z.
        p = np.tile([-0.2, -0.4, -0.6], (3, 1)).astype(np.float32)
        d = np.tile([1, 0, 0], (3, 1)).astype(np.float32)
        result = network.evaluate(p, d, batch_size=2, trace=True)
        logits = np.array([3.5, 6*np.sqrt(1/(4*np.pi)), -np.sqrt(3/(4*np.pi))])
        expected = 1 / (1 + np.exp(-logits))
        np.testing.assert_allclose(result["rgb"], np.tile(expected, (3, 1)), atol=2e-7)
        np.testing.assert_allclose(result["positions_encoded"], 0, atol=1e-7)
        np.testing.assert_allclose(result["density_raw"], 3.5)
        one_batch = network.evaluate(p, d)
        np.testing.assert_allclose(result["rgb"], one_batch["rgb"], atol=1e-7)
        with self.assertRaisesRegex(ValueError, "Zero viewing"):
            network.evaluate(p, np.zeros_like(d))

    def test_srgb_roundtrip(self):
        rgb = np.array([0, 0.01, 0.04, 0.5, 1], np.float32)
        np.testing.assert_allclose(linear_to_srgb(srgb_to_linear(rgb)), rgb, atol=1e-7)

    def test_pointwise_validation_against_analytic_oracle(self):
        network = self.write_network()
        p = np.tile([-0.2, -0.4, -0.6], (10000, 1)).astype(np.float32)
        d = np.tile([1, 0, 0], (10000, 1)).astype(np.float32)
        logits = np.array([3.5, 6*np.sqrt(1/(4*np.pi)), -np.sqrt(3/(4*np.pi))])
        rgb = np.tile(1/(1+np.exp(-logits)), (10000, 1))
        path = self.root / 'analytic.npz'
        np.savez(path, positions=p, directions=d, rgb=rgb,
                 oracle_source='analytic synthetic contract (not a native-model validation)',
                 network_sha256=network.meta['binary_sha256'], network_rgb_space='srgb')
        args = SimpleNamespace(oracle=path, mae_threshold=1e-3)
        report = validate_samples(args, network)
        self.assertTrue(report['passed'])
        self.assertLess(report['rgb']['mae'], 2e-7)
        np.savez(path, positions=p[:1], directions=d[:1], rgb=rgb[:1],
                 oracle_source='analytic synthetic contract',
                 network_sha256=network.meta['binary_sha256'], network_rgb_space='srgb')
        self.assertFalse(validate_samples(args, network)['passed'])

    def test_pointwise_validation_rejects_self_comparison(self):
        network = self.write_network()
        path = self.root / 'self.npz'
        np.savez(path, oracle_source='NumPy reference')
        with self.assertRaisesRegex(ValueError, 'independent'):
            validate_samples(SimpleNamespace(oracle=path, mae_threshold=1e-3), network)

    def test_zbuffer_nearest_surface(self):
        p = np.array([[-1, -1, -2], [1, -1, -2], [0, 1, -2],
                      [-2, -2, -4], [2, -2, -4], [0, 2, -4]])
        depth, _ = rasterize_depth(p, np.array([[3, 4, 5], [0, 1, 2]]), np.eye(4), np.pi/2, 4, 4)
        np.testing.assert_allclose(depth[np.isfinite(depth)], 2)
        self.assertGreater(np.isfinite(depth).sum(), 0)

    def test_metrics_reject_nonfinite_or_wrong_shapes(self):
        with self.assertRaises(ValueError):
            error_metrics(np.ones(3), np.ones(4))
        with self.assertRaises(ValueError):
            error_metrics([np.nan], [0])
        self.assertEqual(error_metrics([0, 1], [0, 0])["mae"], 0.5)


if __name__ == "__main__":
    unittest.main()
