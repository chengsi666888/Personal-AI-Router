"""Exercise both shipped quality bundles without network access."""

import sys
import unittest
from pathlib import Path

import numpy as np


class BundleTest(unittest.TestCase):
    def test_quality_bundles(self):
        root = Path(__file__).resolve().parents[2]
        quality = root / "services/nvpair-model-router/quality-prediction"
        sys.path.insert(0, str(quality))
        self.addCleanup(sys.path.remove, str(quality))
        from mf_router.weights import load_model

        for name in ("mmlu_edge_joint", "mmlu_r64"):
            with self.subTest(bundle=name):
                directory = quality / "mf_router" / "weights" / name
                model, meta = load_model(directory)
                self.assertEqual(meta["name"], name)
                self.assertIn("qwen3.8-27b", meta["models"])
                self.assertEqual(meta["embedding_model"], "all-MiniLM-L6-v2")
                scores = model.predict(np.ones((1, 384), dtype=np.float32))
                self.assertEqual(scores.shape, (1, len(meta["models"])))
                self.assertTrue(np.isfinite(scores).all())
