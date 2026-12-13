import csv
import json
from collections import Counter
from dataclasses import dataclass
from datetime import date
from math import exp
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
HISTORY = ROOT / "data/results/history.csv"
WEATHER = ROOT / "data/training/weather_data.csv"
HAS_WEATHER = HISTORY.is_file() and WEATHER.is_file()
TITLE = "How do transformer models perform on tabular numeric data?"
HOURS = range(1, 25)
EXAMPLES = [(36, 0, 8), (52, 1, 21), (74, 0, 18), (86, 1, 18)]
MODELS = {"tabpfn": "TabPFN v2", "matched": "XGBoost · matched",
          "full": "XGBoost · full", "calendar": "Calendar"}


@dataclass(frozen=True)
class Day:
    date: date
    off: int
    peak: int
    load: list
    temps: list
    temp: float | None


def average(values):
    present = [v for v in values if v is not None]
    return fmean(present) if present else None


def peak_hour(values):
    return max((h for h in HOURS if values[h-1] is not None), key=lambda h: values[h-1])


def read_days(holidays):
    loads, temps = {}, {}
    with (ASSETS / "load.csv").open() as source:
        for row in csv.DictReader(source):
            m, d, y = map(int, row["Date"].split("/"))
            loads.setdefault(date(y, m, d), [None] * 24)[int(row["Hour"])-1] = int(row["Load"])
    if HAS_WEATHER:
        with HISTORY.open() as source:
            for row in csv.DictReader(source):
                day = date.fromisoformat(row["Date"])
                temps.setdefault(day, [None] * 24)[int(row["Hour"])-1] = float(row["observed"])
    for day, values in loads.items():
        hourly = temps.get(day, [None] * 24)
        off = int(day.weekday() >= 5 or day.isoformat() in holidays)
        yield Day(day, off, peak_hour(values), values, hourly, average(hourly))


def read_story():
    metrics = json.loads((ASSETS / "metrics.json").read_text())
    days = list(read_days(set(metrics.pop("holidays"))))
    train = {d.date: d for d in days if d.date.year < 2007}
    test = [d for d in days if d.date.year == 2007]
    indices = {day.date.isoformat(): i for i, day in enumerate(test)}
    for result in metrics.values():
        result["predictions"] = {model: [[None] * 24 for _ in test] for model in result["scores"]}
    with (ASSETS / "predictions.csv").open() as source:
        for row in csv.DictReader(source):
            i, h = indices[row.pop("Date")], int(row.pop("Hour")) - 1
            for column, value in row.items():
                scenario, model = column.split("_")
                metrics[scenario]["predictions"][model][i][h] = float(value)
    return train, test, metrics


train, test, forecasts = read_story()


def profile(days):
    return [average(values) for values in zip(*(d.load for d in days))]


def peak_counts(days):
    counts = Counter(d.peak for d in days)
    return [counts[h] for h in HOURS]


def filter_days(days, month, band):
    def category(t):
        return "cold" if t < 50 else "mild" if t < 70 else "hot"

    return [d for d in days if (not month or d.date.month == month)
            and (band == "all" or category(d.temp) == band)]


def attention(degrees, kind, weather_weight, type_weight):
    scores = [exp(-weather_weight * abs(temp - degrees) / 10 - type_weight * (kind != off))
              for temp, off, _ in EXAMPLES]
    weights = [s / sum(scores) for s in scores]
    return weights, {8: weights[0], 18: weights[2] + weights[3], 21: weights[1]}


def agreement(plural, focus):
    subject, noun, correct, other = ("keys", "cabinet", "are", "is") if plural else ("key", "cabinets", "is", "are")
    if focus == 50:
        choice = "is / are"
        note = f"The votes are tied. The subject “{subject}” calls for “{correct}”."
    elif focus < 50:
        choice = correct
        note = f"“{correct}” agrees with the subject “{subject}”. The closer noun gets less weight."
    else:
        choice = other
        note = f"“{other}” agrees with “{noun}”, but the subject “{subject}” needs “{correct}”."
    return subject, noun, choice, note


def worst_day(test, predictions):
    def loss(i):
        return sum((p - (h == test[i].peak)) ** 2 for h, p in enumerate(predictions[i], 1) if p is not None)
    return test[max(range(len(test)), key=loss)].date


def verdict(result):
    scores = result["scores"]
    gain = 1 - scores["full"][0] / scores["calendar"][0]
    comparison = "trails" if scores["matched"][0] > scores["calendar"][0] else "beats"
    baseline = (f"With 729 training days, XGBoost {'cuts' if gain >= 0 else 'raises'} probability loss by "
                f"{abs(gain):.1%} versus the calendar baseline. With 40 days, it {comparison} that baseline.")
    if "difference" not in result:
        return baseline + " TabPFN results are unavailable for this scenario."
    delta, low, high = result["difference"]
    interval = " That interval includes zero." if low <= 0 <= high else ""
    return (f"On the same 40 training days, TabPFN’s daily loss is {abs(delta):.3f} "
            f"{'lower' if delta < 0 else 'higher'} than XGBoost’s. The 95% paired seven-day block bootstrap "
            f"interval for TabPFN minus XGBoost is [{low:.3f}, {high:.3f}].{interval} {baseline}")


def sample_discussion(test, result):
    scores = result["scores"]
    hits = {model: round(values[1] * len(test)) for model, values in scores.items()}
    match, full = hits["matched"], hits["full"]
    gain = scores["full"][1] - scores["matched"][1]
    comparison = ""
    if "tabpfn" in hits:
        comparison = (f"Given the same 40 historical days, TabPFN got the peak hour right on {hits['tabpfn']} days in 2007 "
                      f"and XGBoost on {match}. ")
    return (comparison + f"Giving XGBoost all 729 days raised its accuracy from {scores['matched'][1]:.1%} "
            f"to {scores['full'][1]:.1%}, a gain of {gain*100:.1f} percentage points. "
            f"That’s {full-match} more correct forecasts over the year.")


def peak_probability(test, result):
    means = {key: fmean(row[day.peak-1] for row, day in zip(rows, test))
             for key, rows in result["predictions"].items()}
    if "tabpfn" not in means:
        return "TabPFN predictions are unavailable for this scenario."
    answer = ("Yes. TabPFN also picked the right hour more often." if means["tabpfn"] > means["matched"]
              else "No. TabPFN picked the right hour more often, but gave it slightly less probability on average.")
    return (f"{answer} With the same 40 days of history, TabPFN assigned an average of {means['tabpfn']:.1%} "
            f"to the hour that actually peaked, compared with {means['matched']:.1%} for XGBoost. "
            f"With all 729 days, XGBoost assigned {means['full']:.1%}. "
            "To get the hour right, a model only needs to rank it first. Brier loss also penalizes "
            "a model for putting too much probability on the wrong hours.")


def takeaway(test, result):
    exact = round(result["scores"]["full"][1] * len(test))
    close = round(result["scores"]["full"][2] * len(test)) - exact
    early = sum(peak_hour(row) < day.peak for day, row in zip(test, result["predictions"]["full"]))
    late = len(test) - exact - early
    return (f"With all 729 days, XGBoost picked the right hour on {exact} of {len(test)} days. "
            f"It missed by just one hour on another {close} days. Across all misses, "
            f"the forecast was early {early} times and late {late} times.")
