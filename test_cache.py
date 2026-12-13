import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import forecast


class CacheTests(unittest.TestCase):
    def test_existing_predictions_are_reused(self):
        inputs = forecast.inputs_digest()
        for scenario in forecast.SCENARIOS:
            self.assertTrue(forecast.cached("xgb", scenario, inputs))
            self.assertFalse(forecast.cached("xgb", scenario, "changed inputs"))
            path = forecast.OUT / f"xgb_{scenario}.csv"
            timestamp = path.stat().st_mtime_ns
            forecast.run("xgb", scenario, inputs=inputs)
            self.assertEqual(timestamp, path.stat().st_mtime_ns)

    @patch("builtins.print", new=Mock())
    def test_tabpfn_cache_isolated_from_project(self):
        model = Mock()
        model.predict_proba.side_effect = lambda x: np.full((len(x), 2), 0.5)
        modules = {"torch": Mock(), "tabpfn": Mock(TabPFNClassifier=Mock(return_value=model))}
        with tempfile.TemporaryDirectory() as tmp, patch.dict("sys.modules", modules):
            folder = Path(tmp)
            weights = folder / "weights"
            weights.write_bytes(b"test")
            with patch.object(forecast, "OUT", folder), patch.object(forecast, "CHECKPOINT", weights):
                def run(force=False):
                    forecast.run("tabpfn", "prior", inputs="test data", force=force)

                run()
                run()
                self.assertEqual(model.fit.call_count, 1)
                self.assertFalse(forecast.cached("tabpfn", "observed", "test data"))
                self.assertFalse(forecast.cached("tabpfn", "prior", "changed data"))
                run(force=True)
                self.assertEqual(model.fit.call_count, 2)
                weights.write_bytes(b"changed")
                self.assertFalse(forecast.cached("tabpfn", "prior", "test data"))
                weights.write_bytes(b"test")
                (folder / "tabpfn_prior.csv").write_bytes(b"incomplete")
                self.assertFalse(forecast.cached("tabpfn", "prior", "test data"))
