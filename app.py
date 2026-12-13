from datetime import date

from shiny import App, reactive, render, req, ui

import charts
import story
import views
from layout import app_ui
from story import HAS_WEATHER, forecasts, test, train

test_index = {day.date: i for i, day in enumerate(test)}
profiles_chart = charts.seasonal(train.values())


def server(input, output, session):
    @reactive.calc
    def plural():
        return bool(input.swap() % 2)

    @reactive.calc
    def words():
        return story.agreement(plural(), input.focus())

    @render.ui
    def sentence():
        return charts.sentence(*words()[:3], input.focus())

    @render.ui
    def shares():
        subject, noun, _, _ = words()
        return ui.div(ui.span(f"“{subject}”  {100-input.focus():g}%"),
                      ui.span(f"“{noun}”  {input.focus():g}%"), class_="between")

    @render.text
    def grammar():
        return words()[3]

    @render.ui
    def examples():
        return views.grammar_table(plural(), input.axis())

    @render.ui
    def profiles():
        return profiles_chart

    @render.ui
    def diagram():
        return views.diagram(*story.attention(input.degrees(), int(input.kind()), input.weatherWeight(), input.typeWeight()))

    @reactive.effect
    @reactive.event(input.reset)
    def reset_weights():
        ui.update_slider("degrees", value=78)
        ui.update_slider("weatherWeight", value=.5)
        ui.update_slider("typeWeight", value=1)
        ui.update_radio_buttons("kind", selected="0")

    @reactive.calc
    def days():
        off = input.off()
        return [day for day in train.values() if off == "all" or day.off == int(off)]

    @render.ui
    def heatmap():
        return views.heatmap(days(), int(input.month()))

    def bind_month(month):
        button = input[f"month_{month}"]

        @reactive.effect
        @reactive.event(button)
        def select_month():
            if button():
                ui.update_select("month", selected=str(month))

    for month in range(1, 13):
        bind_month(month)

    @render.ui
    def explore():
        return views.explore(story.filter_days(days(), int(input.month()), input.band() if HAS_WEATHER else "all"))

    @reactive.calc
    def historical_day():
        req(input.rawDate() in train)
        return train[input.rawDate()]

    @render.text
    def rawTitle():
        day = historical_day()
        return f"Hour {day.peak} reached {day.load[day.peak-1]:,.0f} units"

    @render.ui
    def raw():
        return views.raw(historical_day())

    @reactive.calc
    def result():
        return forecasts[input.scenario()]

    @render.ui
    def scoreboard():
        return views.scoreboard(input.scenario(), result())

    @render.text
    def sample_size():
        return story.sample_discussion(test, result())

    @render.text
    def peak_probability():
        return story.peak_probability(test, result())

    @render.ui
    def weight_results():
        return views.weight_comparison(input.scenario(), result())

    @render.text
    def takeaway():
        return story.takeaway(test, result())

    @reactive.calc
    def index():
        req(input.day() in test_index)
        return test_index[input.day()]

    @reactive.effect
    def boundaries():
        ui.update_action_button("prev", disabled=index() == 0)
        ui.update_action_button("next_day", disabled=index() == len(test)-1)

    @reactive.effect
    @reactive.event(input.prev)
    def previous():
        ui.update_date("day", value=test[max(0, index()-1)].date)

    @reactive.effect
    @reactive.event(input.next_day)
    def following():
        ui.update_date("day", value=test[min(len(test)-1, index()+1)].date)

    @reactive.effect
    @reactive.event(input.worst)
    def worst():
        ui.update_date("day", value=story.worst_day(test, result()["predictions"]["full"]))

    @reactive.effect
    def follow_example():
        if session.clientdata.url_hash() == "#daily":
            ui.update_date("day", value=date(2007, 7, 18))

    @render.text
    def dayTitle():
        return f"Demand peaked at hour {test[index()].peak}"

    @render.text
    def dayNote():
        day = test[index()]
        kind = "Day off" if day.off else "Workday"
        weather = f" · {day.temp:.1f}°F observed mean" if HAS_WEATHER else ""
        return f"Hourly peak probabilities · {kind}{weather} · {day.load[day.peak-1]:,.0f} peak load"

    @render.ui
    def legend():
        return ui.TagList(*(ui.span(story.MODELS[key], style=f"--c:{charts.COLORS[key]}") for key in result()["predictions"]))

    @render.ui
    def forecast_day():
        i = index()
        return views.forecast_day(test[i], {k: rows[i] for k, rows in result()["predictions"].items()})

    @render.download_link(filename="load_hist_data.csv", media_type="text/csv")
    def load_csv():
        return str(story.ASSETS / "load.csv")

    if HAS_WEATHER:
        @render.download_link(filename="weather_2005-2007.zip", media_type="application/zip")
        def weather_zip():
            from io import BytesIO
            from zipfile import ZIP_DEFLATED, ZipFile

            buffer = BytesIO()
            with story.WEATHER.open("rb") as source, ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
                with archive.open("weather_data.csv", "w") as target:
                    target.write(next(source))
                    for row in source:
                        if row.split(b",", 1)[0][-4:] in (b"2005", b"2006", b"2007"):
                            target.write(row)
            yield buffer.getvalue()


app = App(app_ui, server)
