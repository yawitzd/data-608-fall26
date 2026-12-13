from calendar import month_abbr
from math import ceil
from statistics import fmean

from shiny import ui
from shiny.ui import tags as t

import charts
from layout import panel
from story import HAS_WEATHER, HOURS, MODELS, peak_counts, peak_hour, profile, verdict


def table(headers, rows, id):
    return ui.div(t.table(t.thead(t.tr(*(t.th(h) for h in headers))), t.tbody(*rows), id=id), class_="scroll")


def grammar_table(plural, axis):
    rows = []
    for i, (subject, noun) in enumerate([(False, False), (True, True), (not plural, plural), (plural, not plural)]):
        phrase = f"The {'keys' if subject else 'key'} to the {'cabinets' if noun else 'cabinet'} …"
        verb = "?" if i == 3 else "are" if subject else "is"
        across = "across" if axis == "row" and i == 3 else ""
        rows.append(t.tr(t.td(phrase),
                         t.td("Plural" if subject else "Singular", class_="down" if axis == "column" else across),
                         t.td("Plural" if noun else "Singular", class_=across),
                         t.td(verb, class_="unknown" if i == 3 else "")))
    if axis == "row":
        note = "Across the last row, the model can compare the two features. One noun is singular and the other is plural. Which one matters for this label?"
    else:
        note = ("Compare subjects down the column. In the labeled examples, singular subjects take “is” and plural subjects take “are”. "
                f"That pattern suggests “{'are' if plural else 'is'}” for the final row.")
    return ui.TagList(table(["Sentence", "Subject", "Nearby noun", "Verb"], rows, "grammarTable"),
                      ui.p(note, id="axisNote"))


def diagram(weights, totals):
    best = max(totals.values())
    winners = [str(h) for h, v in totals.items() if abs(v-best) < 1e-10]
    return ui.TagList(
        charts.votes(weights, totals),
        ui.div("Tie at hours " if len(winners) > 1 else "Most likely peak at hour ",
               t.b(" and ".join(winners)), " with ", t.b(f"{best:.1%}"), " of the weight.",
               " No hour has a majority." if best < .5 else "", id="decision"),
    )


def heatmap(days, month):
    rows = [ui.div(ui.span(), *(ui.span(h) for h in HOURS), class_="hour-labels")]
    for m in range(1, 13):
        sample = [d for d in days if d.date.month == m]
        counts = peak_counts(sample)
        cells = [ui.span(month_abbr[m], class_="month-name")]
        for hour, n in enumerate(counts, 1):
            share = n / len(sample)
            a = min(1, share/.8)
            color = f"rgb({244-200*a:.0f} {248-121*a:.0f} {252-68*a:.0f})"
            tip = f"{month_abbr[m]} · Hour {hour} was the peak on {n} of {len(sample)} days ({share:.1%})."
            cells.append(ui.span(f"{share:.0%}" if n == max(counts) else "", title=tip,
                                 style=f"background:{color};color:{'white' if a>.82 else charts.INK}", class_="cell"))
        rows.append(ui.input_action_button(f"month_{m}", ui.TagList(*cells), class_="chosen" if month == m else "",
                                           **{"aria-label": f"Filter charts to {month_abbr[m]}"}))
    return ui.TagList(
        ui.div(f"Share of daily peaks by hour · {len(days)} days in 2005–06",
               ui.span("0% ", ui.span(class_="scale"), " 80%+", class_="key"), class_="between fine"),
        ui.div(ui.div(*rows, id="heat"), class_="scroll"),
    )


def explore(days):
    if not days:
        return ui.TagList(*(panel(ui.h3("No days match these filters"),
                                  ui.p("Try all months or a different temperature range.", class_="fine")) for _ in range(2)))
    loads = profile(days)
    shares = [count/len(days) for count in peak_counts(days)]
    title = f"Average load peaks at hour {peak_hour(loads)}"
    peak = ("Multiple hours tie for the most peaks" if shares.count(max(shares)) > 1
            else f"{max(shares):.1%} of days peak at hour {peak_hour(shares)}")
    tips = []
    for h, load, share in zip(HOURS, loads, shares):
        value = "Missing" if load is None else f"{load:,.0f}"
        tips.append(f"Hour {h}\nMean load  {value}\nShare of peaks  {share:.1%}")
    weather = f" · {fmean(d.temp for d in days):.1f}°F average" if HAS_WEATHER else ""
    return ui.TagList(
        panel(ui.h3(title), ui.p(f"Mean load in source units · {len(days)} days{weather}", class_="fine"),
              charts.hourly([(loads, charts.BLUE, "none")], title, tips, low=400, high=2400, small=True)),
        panel(ui.h3(peak), ui.p(f"Share of daily peaks by hour · {len(days)} days", class_="fine"),
              charts.hourly([(shares, charts.ORANGE, "none")], peak, tips, high=max(.4, ceil(max(shares)*5)/5), bars=True, small=True)),
    )


def raw(day):
    tips = [f"Hour {h} missing" if load is None else f"Hour {h}\nLoad  {load:,.0f}" + (f"\nTemperature  {temp:g}°F" if temp is not None else "")
            for h, load, temp in zip(HOURS, day.load, day.temps)]
    return charts.hourly([(day.load, charts.TEAL, "none")], f"System load on {day.date}", tips,
                         low=400, high=2400, actual=day.peak, raw=True)


def model_cell(key):
    return t.td(ui.span(class_="model", style=f"--c:{charts.COLORS[key]}"), MODELS[key])


def scoreboard(scenario, result):
    note = ("This retrospective test gives the models actual temperatures for the entire target day. Those readings were unknown when day-ahead bids were due."
            if scenario == "observed" else
            "We use yesterday’s temperatures as a proxy for today’s weather. Some readings may arrive after the day-ahead bidding deadline. A live test would need archived weather forecasts available at bid time.")
    rows = []
    for key in MODELS:
        matched = key in ("matched", "tabpfn")
        if key not in result["scores"]:
            rows.append(t.tr(model_cell(key), t.td(40), t.td("Awaiting a TabPFN run", colspan=4)))
            continue
        loss, exact, within, total = result["scores"][key]
        fill = f"background:linear-gradient(to right, {charts.COLORS[key]}22 {loss*50}%, transparent 0)"
        rows.append(t.tr(model_cell(key), t.td(40 if matched else 729), t.td(f"{loss:.3f}", style=fill),
                         t.td(f"{exact:.1%}"), t.td(f"{within:.1%}"), t.td(f"{total:.2f}"), class_="match" if matched else ""))
    return ui.TagList(ui.p(note, id="scenarioNote", class_="fine"),
                      table(["Model", "Train days", "Daily Brier ↓", "Exact hour ↑", "Within 1 hr ↑", "Annual loss ↓"], rows, "scoreTable"),
                      ui.p(verdict(result), id="verdict"))


def weight_comparison(scenario, result):
    tests = result["voting"]
    total = len(result["predictions"]["full"])
    rows = []
    for label, test in zip(["Equal votes", "Temperature only", "Example settings", "More weight on temperature",
                            "More weight on day type"], tests, strict=True):
        rows.append(t.tr(t.td(label), t.td(f"{test['temperature']:g}"), t.td(test["day_type"]),
                         t.td(f"{test['hits']} / {total}"), t.td(f"{test['hits']/total:.1%}"),
                         t.td(f"{test['loss']:.3f}"), class_="match" if label == "Example settings" else ""))
    equal, temp, both, hot, kind = tests
    weather = "prior-day" if scenario == "prior" else "observed"
    change = hot["hits"] - both["hits"]
    direction = "more" if change > 0 else "fewer"
    return ui.TagList(
        ui.p(f"Weighted votes using {weather} weather · 40 historical days · {total} test days in 2007", class_="fine"),
        table(["Voting rule", "Temperature", "Day type", "Correct days", "Exact hour ↑", "Daily Brier ↓"], rows, "weightTable"),
        ui.p(f"With equal votes, hour 8 won every day. Giving more say to days with similar temperatures raised "
             f"exact-hour accuracy from {equal['hits']/total:.1%} to {temp['hits']/total:.1%}. "
             f"Adding a day-type weight of 1 left the hit count unchanged, but improved Brier loss "
             f"from {temp['loss']:.3f} to {both['loss']:.3f}."),
        ui.p(f"Starting from the shaded row, raising the temperature weight to 4 produced {abs(change)} {direction} "
             f"correct picks and a worse Brier score. Raising the day-type weight instead cost "
             f"{both['hits']-kind['hits']} correct picks. A large weight lets a few similar days dominate the vote."),
    )


def forecast_day(day, predictions):
    series, rows, tips = [], [], []
    for key, values in predictions.items():
        series.append((values, charts.COLORS[key], "5 4" if key == "calendar" else "none"))
        pick = peak_hour(values)
        gap = pick - day.peak
        timing = "on time" if gap == 0 else f"{abs(gap)} h {'early' if gap < 0 else 'late'}"
        rows.append(t.tr(model_cell(key), t.td(pick), t.td(timing), t.td(f"{values[day.peak-1]:.1%}")))
    for i, load in enumerate(day.load):
        if load is None:
            tips.append(f"Hour {i+1} absent")
        else:
            lines = [f"Hour {i+1} · Load {load:,.0f}"] + [f"{MODELS[k]}  {v[i]:.1%}" for k, v in predictions.items()]
            tips.append("\n".join(lines))
    return ui.TagList(charts.hourly(series, f"Peak probabilities for {day.date}", tips, actual=day.peak),
                      table(["Forecast", "Top hour", "Forecast timing", "Probability at actual peak"], rows, "dayResult"))
