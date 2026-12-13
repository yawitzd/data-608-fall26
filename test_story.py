import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import forecast
import export_results


class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = forecast.prepare()

    def test_clock_labels(self):
        history = self.frame
        self.assertEqual(len(history), 26277)
        self.assertTrue(history.groupby("Date").peak.sum().eq(1).all())
        self.assertTrue(history.loc[history.peak.eq(1)].index.equals(pd.Index(history.groupby("Date").Load.idxmax())))
        self.assertEqual(history.groupby("Date").size().eq(23).sum(), 3)

    def test_design(self):
        train = self.frame[(self.frame.Date > "2005-01-01") & (self.frame.year < 2007)]
        matched = forecast.context(train)
        self.assertEqual(train.Date.nunique(), 729)
        self.assertEqual(len(matched), 960)
        self.assertEqual(matched.peak.sum(), 40)
        x = forecast.features(matched, "prior")
        self.assertEqual(x.shape, (960, 16))
        self.assertFalse({"Load", "peak", "observed"} & set(x.columns))
        table = self.frame.pivot(index="Date", columns="Hour", values="observed")
        yesterday = table.interpolate(axis=1).shift().stack()
        np.testing.assert_allclose(x.temp, yesterday.loc[pd.MultiIndex.from_frame(matched[forecast.KEY])])

    def test_backtests(self):
        actual = self.frame[self.frame.year.eq(2007)].reset_index(drop=True)
        for scenario in forecast.SCENARIOS:
            predictions = pd.read_csv(forecast.OUT / f"xgb_{scenario}.csv", parse_dates=["Date"])
            pd.testing.assert_frame_equal(predictions[forecast.KEY + ["peak"]], actual[forecast.KEY + ["peak"]].astype({"peak": int}))
            frame, metrics = export_results.backtest(scenario)
            for model, p in frame.items():
                self.assertEqual(len(p), len(actual))
                np.testing.assert_allclose(p.groupby(level="Date").sum(), 1)
                loss, exact, within, total = metrics["scores"][model]
                self.assertAlmostEqual(total, loss * 365)
                self.assertLessEqual(exact, within)

    def test_weight_comparison(self):
        for scenario, hits in [("prior", [61, 141, 141, 134, 116]), ("observed", [61, 145, 145, 147, 122])]:
            scores = export_results.voting_results(self.frame, scenario)
            self.assertEqual([s["hits"] for s in scores], hits)
            self.assertLess(scores[2]["loss"], scores[1]["loss"])
            self.assertGreater(scores[3]["loss"], scores[2]["loss"])

    def test_public_export(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            export_results.export(folder)
            self.assertEqual({p.name for p in folder.iterdir()}, {"load.csv", "predictions.csv", "metrics.json"})
            load = pd.read_csv(folder / "load.csv")
            self.assertEqual(list(load), ["Date", "Hour", "Load"])
            pd.testing.assert_frame_equal(load, pd.read_csv(forecast.DATA / "load_hist_data.csv"))
            models = ("calendar", "full", "matched", "tabpfn")
            columns = [f"{s}_{m}" for s in forecast.SCENARIOS for m in models]
            predictions = pd.read_csv(folder / "predictions.csv")
            self.assertEqual(list(predictions), forecast.KEY + columns)
            self.assertEqual(len(predictions), 8759)
            metrics = json.loads((folder / "metrics.json").read_text())
            self.assertEqual(set(metrics), {"holidays", "prior", "observed"})
            for scenario in forecast.SCENARIOS:
                self.assertEqual(set(metrics[scenario]), {"scores", "difference", "voting"})


if __name__ == "__main__":
    unittest.main()
