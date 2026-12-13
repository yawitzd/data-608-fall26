"""Estimate one probability distribution over each day's recorded hours."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "training"
OUT = ROOT / "data" / "results"
KEY = ["Date", "Hour"]
CHECKPOINT = Path(os.getenv("TABPFN_V2_CHECKPOINT", ROOT / "data" / "model_cache" / "tabpfn-v2-classifier-v2_default.ckpt")).expanduser()
SCENARIOS = ["observed", "prior"]
V2_SHA = "cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49"


def weather_csv():
    with (DATA / "weather_data.csv").open("rb") as source:
        header = next(source)
        return header + b"".join(row for row in source if row.split(b",", 1)[0][-4:] in (b"2005", b"2006", b"2007"))


def read(name):
    return pd.read_csv(DATA / name, parse_dates=["Date"])


def prepare():
    load = read("load_hist_data.csv").drop_duplicates().sort_values(KEY)
    assert not load.duplicated(KEY).any()
    load["peak"] = load.index.isin(load.groupby("Date").Load.idxmax()).astype(int)
    frame = load.reset_index(drop=True)
    weather = read("weather_data.csv")
    weather = weather[weather.Date.isin(frame.Date.unique())].groupby(KEY + ["Station ID"]).Temperature.mean()
    temp = weather.groupby(KEY).median().unstack()
    prior = temp.interpolate(axis=1).shift(1)
    for scenario, hourly in zip(SCENARIOS, [temp, prior]):
        frame = frame.join(hourly.stack().rename(scenario), on=KEY)
    dates = frame.Date.dt
    holidays = USFederalHolidayCalendar().holidays(frame.Date.min(), frame.Date.max())
    frame["off"] = (dates.dayofweek.ge(5) | frame.Date.isin(holidays)).astype(int)
    frame["month"] = dates.month
    frame["year"] = dates.year
    assert frame.observed.notna().all() and frame.loc[frame.Date.gt(frame.Date.min()), "prior"].notna().all()
    return frame


def features(frame, scenario):
    x = frame[["Hour", "off"]].copy()
    angle = 2 * np.pi * (frame.Date.dt.dayofyear - 1) / np.where(frame.Date.dt.is_leap_year, 366, 365)
    x["year_sin"], x["year_cos"] = np.sin(angle), np.cos(angle)
    for i in range(1, 4):
        angle = 2 * np.pi * i * (frame.Hour - 1) / 24
        x[f"sin{i}"], x[f"cos{i}"] = np.sin(angle), np.cos(angle)
    x["temp"] = frame[scenario]
    daily = frame.groupby("Date")[scenario]
    for stat in ["mean", "min", "max"]:
        x[stat] = daily.transform(stat)
    x["range"] = x["max"] - x["min"]
    x["deviation"] = x.temp - x["mean"]
    return x


def context(train):
    complete = train.groupby("Date").Hour.size().eq(24)
    dates = complete[complete].index
    selected = dates[np.linspace(0, len(dates) - 1, 40, dtype=int)]
    return train[train.Date.isin(selected)]


def normalize(weights, test):
    w = pd.Series(np.asarray(weights, dtype=float), index=test.index)
    p = w / w.groupby(test.Date).transform("sum")
    assert p.between(0, 1).all() and np.allclose(p.groupby(test.Date).sum(), 1)
    return p


def seasonal(train, test):
    peaks = train[train.peak.eq(1)]
    prior = peaks.Hour.value_counts().reindex(range(1, 25), fill_value=0) + 1
    keys = ["month", "off", "Hour"]
    counts = peaks.groupby(keys).size().rename("n")
    score = test.join(counts, on=keys).n.fillna(0) + 12 * test.Hour.map(prior / prior.sum())
    return normalize(score, test)


def fit_tabpfn(x, y, new, test):
    if not CHECKPOINT.is_file():
        raise FileNotFoundError("Run bash setup.sh to install the TabPFN v2 checkpoint.")
    import torch
    from tabpfn import TabPFNClassifier

    torch.set_num_threads(4)
    clf = TabPFNClassifier(model_path=CHECKPOINT, device="cpu", n_estimators=4, random_state=42)
    clf.fit(x, y)
    dates = test.Date.unique()
    chunks = []
    for i in range(0, len(dates), 7):
        batch = new[test.Date.isin(dates[i:i + 7])]
        chunks.append(clf.predict_proba(batch)[:, 1])
    return np.concatenate(chunks)


def fit_xgb(x, y, new, test):
    from xgboost import XGBClassifier

    clf = XGBClassifier(n_estimators=140, max_depth=4, learning_rate=0.06,
                        min_child_weight=4, random_state=42, n_jobs=4, tree_method="hist")
    return clf.fit(x, y).predict_proba(new)[:, 1]


def estimate(train, test, scenario, model="xgb"):
    x, y, new = features(train, scenario), train.peak.astype(int), features(test, scenario)
    fit = fit_tabpfn if model == "tabpfn" else fit_xgb
    raw = fit(x, y, new, test)
    raw = np.clip(raw.astype(float), 1e-6, 1 - 1e-6)
    return normalize(raw / (1 - raw), test)


def score(test, p):
    picks = test.loc[p.groupby(test.Date).idxmax()].set_index("Date").Hour
    truth = test[test.peak.eq(1)].set_index("Date").Hour
    error = (p - test.peak).pow(2).groupby(test.Date).sum()
    return dict(loss=error.mean(), total=error.sum(), exact=picks.eq(truth).mean(),
                within=(picks - truth).abs().le(1).mean())


def save(frame, name):
    temp = OUT / f"{name}.{os.getpid()}.tmp"
    frame.to_csv(temp, index=False, float_format="%.12g")
    temp.replace(OUT / name)


def inputs_digest():
    digest = hashlib.sha256((DATA / "load_hist_data.csv").read_bytes())
    digest.update(weather_csv())
    return digest.hexdigest()


def cache_key(model, scenario, inputs):
    functions = [read, prepare, features, context, normalize, estimate, run]
    if model == "tabpfn":
        functions.append(fit_tabpfn)
    else:
        functions.extend([fit_xgb, seasonal])
    digest = hashlib.sha256(f"{model}:{scenario}:{inputs}".encode())
    for fn in functions:
        digest.update(inspect.getsource(fn).encode())
    if model == "tabpfn":
        weights = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() if CHECKPOINT.is_file() else V2_SHA
        digest.update(weights.encode())
    return digest.hexdigest()


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cached(model, scenario, inputs):
    path = OUT / f"{model}_{scenario}.json"
    if not path.exists():
        return False
    try:
        record = json.loads(path.read_text())
        if record["key"] != cache_key(model, scenario, inputs):
            return False
        if model == "xgb" and record["history"] != checksum(OUT / "history.csv"):
            return False
        return record["predictions"] == checksum(path.with_suffix(".csv"))
    except (FileNotFoundError, KeyError, json.JSONDecodeError):
        return False


def run(model="xgb", scenario="observed", *, force=False, inputs=None):
    inputs = inputs or inputs_digest()
    if not force and cached(model, scenario, inputs):
        print(f"Using cached {model} predictions for {scenario} weather.")
        return
    record = {"key": cache_key(model, scenario, inputs)}
    OUT.mkdir(exist_ok=True)
    data = prepare()
    history = data[data.Date.gt(data.Date.min())]
    train = history[history.year.lt(2007)]
    matched = context(train)
    test = history[history.year.eq(2007)]
    assert len(matched) == 960 and test.Date.nunique() == 365
    probs = test[KEY + ["peak"]].copy()
    if model == "xgb":
        probs["calendar"] = seasonal(train, test)
        probs["full"] = estimate(train, test, scenario)
        probs["matched"] = estimate(matched, test, scenario)
    else:
        probs["tabpfn"] = estimate(matched, test, scenario, model)
    for col in probs.columns[3:]:
        print(scenario, col, {k: round(float(v), 5) for k, v in score(test, probs[col]).items()})
    if model == "xgb":
        save(data[KEY + ["Load", "observed", "off", "peak"]], "history.csv")
        record["history"] = checksum(OUT / "history.csv")
    path = OUT / f"{model}_{scenario}.csv"
    save(probs, path.name)
    record["predictions"] = checksum(path)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(record, indent=2) + "\n")
    temp.replace(path.with_suffix(".json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["xgb", "tabpfn"], default="xgb")
    parser.add_argument("--scenario", choices=SCENARIOS + ["both"], default="both")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--force", action="store_true", help="Refit even when cached predictions match")
    mode.add_argument("--check", action="store_true", help="Check saved results without fitting")
    args = parser.parse_args()
    scenarios = SCENARIOS if args.scenario == "both" else [args.scenario]
    inputs = inputs_digest()
    if args.check:
        ready = True
        for scenario in scenarios:
            valid = cached(args.model, scenario, inputs)
            print(args.model, scenario, "cached" if valid else "missing or stale")
            ready &= valid
        raise SystemExit(0 if ready else 1)
    for scenario in scenarios:
        run(args.model, scenario, force=args.force, inputs=inputs)
