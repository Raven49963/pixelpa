"""Smoke tests for the public V14 release, including ADS summary consistency."""

import json
import unittest

import numpy as np
from v14.acquire import select
from v14.model import ROOT, Predictor, metrics
from v14.walsh import coefficients, evaluate


class Release(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Predictor()

    def test_inference(self):
        for name, expected in [
            ("pure", [65.16833, 57.08229, 39.69464, -8.52214]),
            ("hybrid", [65.12825, 60.98866, 40.14567, -9.82221]),
        ]:
            with self.subTest(name=name), np.load(ROOT / f"examples/v14_{name}.npz") as src:
                pred = self.model.predict(src["pixels"], src.get("tl"))
                np.testing.assert_allclose(pred["metrics"][0], expected, atol=0.002)
                self.assertEqual(pred["decision"].tolist(), ["SEND_HB"])
                self.assertEqual(pred["curves"].shape, (1, 18))
                self.assertTrue((pred["width"] > 0).all())
                path = ROOT / f"benchmarks/v14_{name}_ads11.json"
                ads = json.loads(path.read_text(encoding="utf8"))
                curves = np.concatenate([ads[k] for k in ("pae", "pout", "s11")])
                self.assertEqual(len(curves), 33)
                np.testing.assert_allclose(metrics(curves[None])[0], ads["metrics"], atol=1e-5)

    def test_geometry_and_tl(self):
        with np.load(ROOT / "examples/v14_pure.npz") as src:
            p = src["pixels"]
        self.assertEqual(self.model.em(p).shape, (2, 80, 6))
        for bad in (p[:1], np.zeros_like(p)):
            with self.assertRaises(ValueError):
                self.model.predict(bad)
        for tl in (np.ones((16,)), np.zeros((1, 16)), np.full((1, 16), np.nan)):
            with self.assertRaises(ValueError):
                self.model.predict(p, tl)

    def test_acquisition(self):
        m = np.array([[64.0, 55.0, 39.0, -8.0], [63.0, 53.0, 39.5, -9.0], [65.0, 57.0, 40.0, -7.8]])
        spread = np.ones_like(m) * 0.1
        bank = {"pred": m, "spread": spread, "truth": m}
        ids, log = select(bank, {"metrics": m, "spread": spread}, 2, 42)
        self.assertEqual(len(set(ids)), 2)
        self.assertEqual(log[-1]["method"], "D-optimal")

    def test_walsh(self):
        fit = coefficients(np.array([1.0]), np.array([[3.0], [4.0]]), {(0, 1): np.array([10.0])})
        np.testing.assert_allclose(
            evaluate(np.array([[0, 0], [0, 1], [1, 0], [1, 1]]), fit).ravel(), [1, 4, 3, 10]
        )


if __name__ == "__main__":
    unittest.main()
