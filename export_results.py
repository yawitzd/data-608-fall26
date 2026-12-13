"""Export the public dashboard inputs from verified local backtests."""
import json

import numpy as np
import pandas as pd

import forecast
from forecast import DATA, OUT

ASSETS = forecast.ROOT / "assets"


def backtest(scenario, inputs=None):
    inputs = inputs or forecast.inputs_digest()
    for model in ("xgb", "tabpfn"):
        if not forecast.cached(model, scenario, inputs):
            raise ValueError(f"Missing or stale {model} results for {scenario}. Run forecast.py --model {model}.")
    test = pd.read_csv(OUT / f"xgb_{scenario}.csv")
    columns = ["calendar", "full", "matched"]
    tab = OUT / f"tabpfn_{scenario}.csv"
    other = pd.read_csv(tab)
    assert other[["Date", "Hour", "peak"]].equals(test[["Date", "Hour", "peak"]])
    test["tabpfn"] = other.tabpfn
    columns.append("tabpfn")
    scores = {}
    losses = {}
    for name in columns:
        p = test[name]
        by_day = p.groupby(test.Date)
        assert p.between(0, 1).all() and np.allclose(by_day.sum(), 1)
        loss = (p - test.peak).pow(2).groupby(test.Date).sum().to_numpy()
        losses[name] = loss
        error = np.abs(test.loc[by_day.idxmax(), "Hour"].to_numpy() - test.loc[test.peak.eq(1), "Hour"].to_numpy())
        scores[name] = [loss.mean(), (error == 0).mean(), (error <= 1).mean(), loss.sum()]
    delta = losses["tabpfn"] - losses["matched"]
    rng = np.random.default_rng(42)
    starts = rng.integers(0, len(delta), (4000, 53, 1))
    idx = (starts + np.arange(7)).reshape(4000, -1)[:, :len(delta)] % len(delta)
    difference = [delta.mean(), *np.quantile(delta[idx].mean(axis=1), [.025, .975])]
    return test.set_index(forecast.KEY)[columns], dict(scores=scores, difference=difference)


def voting_results(frame, scenario):
    train = frame[(frame.Date > frame.Date.min()) & (frame.year < 2007)]
    sample = forecast.context(train)
    test = frame[frame.year == 2007]

    def days(rows):
        return rows.groupby("Date").agg(temp=(scenario, "mean"), off=("off", "first"))

    past, targets = days(sample), days(test)
    distance = np.abs(targets.temp.to_numpy()[:, None] - past.temp.to_numpy()) / 10
    mismatch = targets.off.to_numpy()[:, None] != past.off.to_numpy()
    votes = np.eye(24)[sample.loc[sample.peak.eq(1), "Hour"] - 1]
    truth = test.loc[test.peak.eq(1), "Hour"].to_numpy() - 1
    available = test.pivot(index="Date", columns="Hour", values="peak").notna().to_numpy()
    results = []
    for temperature, day_type in [(0, 0), (.5, 0), (.5, 1), (4, 1), (.5, 4)]:
        totals = (np.exp(-temperature * distance - day_type * mismatch) @ votes) * available
        probabilities = totals / totals.sum(axis=1, keepdims=True)
        hits = int((probabilities.argmax(axis=1) == truth).sum())
        loss = ((probabilities - np.eye(24)[truth]) ** 2).sum(axis=1).mean()
        results.append(dict(temperature=temperature, day_type=day_type, hits=hits, loss=float(loss)))
    return results


def export(folder=ASSETS):
    inputs = forecast.inputs_digest()
    frame = forecast.prepare()
    dates = frame.Date.dt
    holidays = frame.loc[frame.off.eq(1) & dates.dayofweek.lt(5), "Date"].drop_duplicates()
    metrics = {"holidays": holidays.dt.strftime("%Y-%m-%d").tolist()}
    tables = []
    for scenario in forecast.SCENARIOS:
        predictions, metrics[scenario] = backtest(scenario, inputs)
        metrics[scenario]["voting"] = voting_results(frame, scenario)
        tables.append(predictions.add_prefix(scenario + "_"))
    load = pd.read_csv(DATA / "load_hist_data.csv", usecols=["Date", "Hour", "Load"])
    folder.mkdir(exist_ok=True)
    load.to_csv(folder / "load.csv", index=False)
    pd.concat(tables, axis=1).to_csv(folder / "predictions.csv", float_format="%.12g")
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    export()
