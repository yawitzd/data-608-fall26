from calendar import month_abbr

from shiny import ui
from shiny.ui import tags as t

from story import HAS_WEATHER, ROOT, TITLE, test, train


def switch(id, label, choices):
    return ui.div(ui.input_radio_buttons(id, label, choices, inline=True), class_="switch")


def between(*items):
    return ui.div(*items, class_="between")


def panel(*items):
    return t.figure(*items, class_="panel")


def language():
    return t.section(
        ui.h1(TITLE),
        t.p("Transformers changed how computers generate text. When a large language model (LLM) finishes a sentence, it uses self-attention to weigh relationships among words and their positions in the text. Researchers have adapted that idea to numerical data. If transformers are so good at identifying relationships in text, how well can they identify relationships within the rows and columns of a table?", class_="lead"),
        t.h2("Visualizing how transformers work"),
        ui.HTML('<p>Here’s a toy example of self-attention in a transformer. The model needs to decide whether the next verb should agree with a singular or plural noun. Should “The key to the cabinets …” continue with <b>is</b> or <b>are</b>? The nearest noun is plural, but the subject is singular. A model that relies on the nearest noun will get this one wrong.</p>'),
        t.figure(
            between(ui.h3("Attention changes how much each word counts"),
                    ui.input_action_button("swap", "Swap singular and plural")),
            t.p("Move the slider toward the nearby noun. Watch the connection widths and the predicted verb change together.", class_="fine"),
            ui.output_ui("sentence"),
            ui.div(
                ui.output_ui("shares"),
                ui.input_slider("focus", "Attention assigned to the nearby noun", 0, 100, 20, post="%", width="100%"),
                ui.output_text("grammar", container=ui.p),
                class_="weightControl",
            ),
            t.figcaption("This illustration gives each noun a vote for its verb. The weights are illustrative. They do not come from a trained language model."),
            class_="panel example",
        ),
        ui.HTML('<div class="notes"><div><h3>How attention works</h3><p>A language model splits text into tokens, which can be words or pieces of words. It represents each token with numbers. At the last position, a <b>query</b> describes what information would help. The model scores how well that query matches each token’s <b>key</b>.</p></div><div><h3>How the model picks a word</h3><p>A function called <b>softmax</b> turns those scores into weights that sum to one. Attention uses the weights to combine the information each token carries, its <b>value</b>. Many attention heads and layers refine that information before the model assigns probabilities to possible next tokens.</p></div></div>'),
        id="attention",
    )


def tables():
    return t.section(
        t.h2("Applying the same concepts to 2-D tables"),
        t.p("Choosing between two verbs is a classification task. Let's assign each sentence a row, describe its two nouns in separate columns and put the correct verb in the last column. Then the question becomes, which label belongs in the empty cell?"),
        panel(
            between(ui.h3("Two directions of attention"),
                    switch("axis", "Direction", {"row": "Across a row", "column": "Down a column"})),
            t.p("Switch directions to see the information available for a prediction. The last row follows the sentence above.", class_="fine"),
            ui.output_ui("examples"),
            t.figcaption("These invented rows illustrate how a model can compare features and examples. The highlighting shows which cells can interact, without assigning learned weights."),
        ),
        ui.HTML('<div class="notes"><div><h3>What TabPFN learns in advance</h3><p>TabPFN is a transformer built for tables. During pretraining, it practiced predicting hidden labels across many synthetic datasets. Its attention layers alternate between comparing features within a row and comparing examples within a column.</p></div><div><h3>What we supply at prediction time</h3><p>We give TabPFN labeled examples and new rows with unknown labels. It uses the examples as context to predict those labels while keeping its network weights fixed. That ability to learn from examples in the input is called <b>in-context learning</b>.</p></div></div>'),
        id="tables",
    )


def sample_table():
    days = {d.date.isoformat(): d for d in [*train.values(), *test]}
    headers = ["Date", "Hour", "Day type"]
    if HAS_WEATHER:
        headers.append("Temperature")
    rows = []
    for key in ("2006-07-16", "2006-08-04", "2007-07-18"):
        day = days[key]
        values = [day.date.strftime("%B %d, %Y").replace(" 0", " "), 18, "Weekend" if day.off else "Workday"]
        if HAS_WEATHER:
            values.append(f"{day.temps[17]:g}°F")
        hidden = day.date.year == 2007
        values.append("?" if hidden else "Yes" if day.peak == 18 else "No")
        rows.append(t.tr(*(t.td(v) for v in values), class_="match" if hidden else ""))
    head = t.tr(*(t.th(h) for h in [*headers, "Daily peak?"]))
    return ui.div(t.table(t.thead(head), t.tbody(*rows)), class_="scroll")


def demand():
    return t.section(
        ui.div(
            ui.HTML('<div><h2>Predicting peak demand in the day-ahead market</h2><p>In my day job, I work with electricity data. One question I’m interested in is when demand will peak tomorrow. In the day-ahead market, suppliers offer to generate electricity for specific hours, and buyers bid for the power they expect to need.</p><p>Suppose demand peaks at hour 17, but a buyer expected the peak at hour 18. That buyer could come up short in one hour and have more power scheduled than needed in the next. The cost depends on how real-time prices compare with day-ahead prices.</p><p>Traders can use their own demand forecasts to form a view on those price differences. I’m testing one part of that problem. Can TabPFN assign more probability to the actual peak hour than XGBoost, a model that has traditionally excelled at classification tasks?</p></div>'),
            t.figure(
                ui.h3("Average demand peaks ten hours later in summer"),
                ui.p("Hourly system load in 2005–06, in the original units", class_="fine"),
                ui.output_ui("profiles"),
                t.figcaption("Hours 1 to 24. Winter is defined as December through February; summer is June through August."),
            ),
            class_="hero",
        ),
        t.h3("Which past days would you trust?"),
        t.p("Suppose tomorrow is a hot workday. Would you learn more from a cooler workday or a hotter Sunday? Try changing the importance of weather and day type. Each past day contributes its share of attention to the hour when demand peaked."),
        ui.div(
            ui.div(
                between(t.b("Tomorrow"), ui.input_action_button("reset", "Reset ↺")),
                ui.input_slider("degrees", "Mean temperature", 30, 90, 78, post="°F", width="100%"),
                switch("kind", "Day type", {"0": "Workday", "1": "Weekend"}),
                ui.div(t.b("Similarity weights"), class_="weights"),
                ui.input_slider("weatherWeight", "Avg. temp (F)", 0, 4, .5, step=.1, width="100%"),
                ui.input_slider("typeWeight", "Day type", 0, 4, 1, step=.1, width="100%"),
                class_="controls",
            ),
            ui.output_ui("diagram", class_="flow"),
            class_="lab",
        ),
        t.p("In this model, I'll take four fictional days to illustrate weighted voting. Slide the weights for 'Avg. temp' and 'Day type' to zero to give each day equal weight. These controls change only the example.", class_="caption"),
        ui.HTML('<details><summary>How the illustration calculates each vote</summary><p>Each day starts with a score of zero. Subtract the temperature weight for every 10°F of difference, then subtract the day-type weight for a mismatch. Softmax gives each day a share equal to exp(score) divided by the sum of exp(score) across all four days.</p></details>'),
        ui.HTML('<div class="sub"><h3>From one row per day to one row per hour</h3><p>In the real experiment, each hour is a candidate for the daily peak. We encode the hour, time of year, day type and temperature in columns. Each historical row gets a 1 if its load was the highest that day and a 0 otherwise. We hide those labels for 2007.</p></div>'),
        panel(
            t.h3("What should the model predict for July 18?"),
            t.p("A sample of the model inputs at hour 18. We withhold the 2007 label until scoring.", class_="fine"),
            sample_table(),
            t.figcaption(
                "Temperature alone leaves out important context. The first and third rows have identical temperatures but different day types. These readings show what actually happened, which a trader could only forecast in advance. " if HAS_WEATHER else "The historical examples show how the peak can vary by day. ",
                t.a("See what happened on July 18.", href="#daily", id="follow"),
            ),
        ),
        id="case",
    )


def history():
    months = {"0": "All months", **{str(i): month_abbr[i] for i in range(1, 13)}}
    bands = {"all": "All temperatures", "cold": "Below 50°F", "mild": "50 to under 70°F", "hot": "70°F and up"}
    return t.section(
        t.h2("How often does the peak really move?"),
        t.p("The seasonal averages hide day-to-day variation. To see how predictable the peak is, we can count how often demand peaked at each hour across the 730 days in 2005 and 2006. A darker square means more days peaked at that hour."),
        panel(
            between(ui.h3("Where the daily peak falls"),
                    switch("off", "Day type", {"all": "All days", "0": "Workdays", "1": "Days off"})),
            ui.output_ui("heatmap"),
            ui.p("Select a month or square to update both charts. Hover over a square to see its exact count.", class_="caption"),
        ),
        t.p("The dataset reports total system load without a breakdown by building type. Days off include weekends and observed US federal holidays.", class_="caption"),
        ui.HTML('<div class="sub"><h3>Hot days tend to peak later</h3><p>In 2005–06, when the daily average was below 50°F, 74% of days peaked before hour 12. At 70°F or above, 88% peaked between hours 16 and 19. On cold days the most common peak shifted from hour 8 on workdays to hour 9 on days off.</p></div>'),
        ui.div(
            ui.div(ui.h3("Explore the load curve and peak timing"),
                   ui.p("Filter by daily mean temperature or month. Both charts follow the day type above." if HAS_WEATHER else "Filter by month. Both charts follow the day type above.", class_="caption")),
            ui.div(ui.input_select("month", "Month", months, width="132px"),
                   ui.input_select("band", "Mean temperature", bands, width="185px") if HAS_WEATHER else None, class_="filters"),
            class_="between sub",
        ),
        ui.output_ui("explore", class_="pair"),
        t.p(("For each hour we take the median temperature across 28 stations, then average those hourly readings for the day. " if HAS_WEATHER else "") + "Load units were unspecified in the dataset but are assumed to be GW. The highest point on an average curve can differ from the most frequent daily peak.", class_="caption"),
        t.details(
            t.summary("Inspect an original day"),
            between(ui.output_text("rawTitle", container=ui.h3),
                    ui.input_date("rawDate", "Historical day", value="2006-07-17", min="2005-01-01", max="2006-12-31", width="144px")),
            ui.p("Hourly system load and regional temperature. Hover or tap a point to see both." if HAS_WEATHER else "Hover or tap a point to see the hourly system load.", class_="fine"),
            ui.output_ui("raw"),
        ),
        id="history",
    )


def results():
    return t.section(
        t.h2("How well did the models predict 2007?"),
        t.p("We limit the comparison to 40 complete days spread across 2005 and 2006 so TabPFN can run locally on a CPU. That gives each model 960 labeled hours. We score the probability assigned to every recorded hour across all 365 days of 2007."),
        t.p("Compare the two shaded rows to judge the models on equal data. The other rows show how much XGBoost gains from all 729 eligible days and how well a simple calendar rule performs."),
        panel(
            between(ui.h3("Which forecast has the lowest error?"),
                    switch("scenario", "Weather input", {"prior": "Prior-day weather", "observed": "Observed weather"})),
            ui.output_ui("scoreboard"),
        ),
        t.p("Daily Brier loss measures how close the probabilities came to the outcome, 1 for the peak hour and 0 for every other hour. We add the squared errors within each day and average across days. A perfect forecast scores zero. Annual loss sums all 365 daily losses.", class_="caption"),
        ui.div(
            ui.h3("How much did the sample size matter?"),
            ui.output_text("sample_size", container=ui.p),
            t.p("I gave TabPFN 40 days of local history, just 5.5% of the 729 days available to XGBoost. Those 960 hourly rows contain only 40 peaks. Take July, for example. The small sample included just one July day off. The full training set included 22."),
            t.p("Since I tested only one 40-day sample and never gave TabPFN all 729 days, I can’t tell how it would have done with the extra history. If I had access to a large GPU, or budget to test TabPFN on cloud, I'd train on the full history."),
            class_="sub",
        ),
        ui.div(
            ui.h3("Did TabPFN put more probability on the actual peak?"),
            ui.output_text("peak_probability", container=ui.p),
            class_="sub",
        ),
        t.figure(
            t.h3("Do stronger weights improve accuracy?"),
            t.p("I tested the voting rule from the four-day example on the same 40 historical days. Each day votes for its own peak hour. The two weights determine how much that vote counts. This is a separate experiment. Changing these weights leaves the TabPFN and XGBoost forecasts unchanged."),
            ui.output_ui("weight_results"),
            t.figcaption("The weather switch above changes this comparison. I’d use a separate validation period to choose weights for future forecasts."),
            id="weights_test", class_="panel",
        ),
        ui.HTML('<div class="sub" id="daily"><h3>Which hour would I have planned for?</h3><p>Each model’s top pick is the hour it considered most likely to peak. The red dashed line marks the actual peak. Pick a day to see whether the forecast pointed to an earlier or later hour, and how much probability the model gave the right one.</p></div>'),
        panel(
            between(
                ui.output_text("dayTitle", container=ui.h3),
                ui.div(
                    ui.input_action_button("prev", "‹", title="Previous day"),
                    ui.input_date("day", "Test day", value="2007-07-18", min="2007-01-01", max="2007-12-31", width="144px"),
                    ui.input_action_button("next_day", "›", title="Next day"),
                    class_="filters",
                ),
            ),
            ui.output_text("dayNote", container=ui.p).add_class("fine"),
            between(ui.output_ui("legend"), ui.input_action_button("worst", "Worst day for full XGBoost ↗")),
            ui.output_ui("forecast_day"),
        ),
        ui.HTML('<details><summary>Model inputs and scoring decisions</summary><p>We use hour, day type, annual and hourly sine and cosine terms, hourly temperature, the daily mean, minimum, maximum, range and deviation from the mean. Load determines the label only. Each classifier’s hourly odds are divided by their daily sum. The calendar reference uses historical peak frequencies by month and day type, smoothed toward the overall distribution.</p><p>We exclude January 1, 2005 from training because prior-day weather is unavailable. Repeated clock labels count once, and a tied maximum goes to the earliest hour. Missing spring hours receive no probability. We interpolate a missing hour only when using yesterday’s weather profile.</p></details>'),
        ui.div(ui.h3("How useful is the forecast for a day-ahead bid?"),
               ui.output_text("takeaway", container=ui.p), class_="sub"),
        t.p("However, on the 40-day subset, TabPFN outperformed XGBoost. For our test case, this is interesting, but not conclusive. Enough to indicate I'd explore this model more, provided the cost of inference and training is less than what I'd make from a daily trade."),
        t.p("The distinction matters because bids are hourly. These data tell us how often a forecast pointed to the right hour. To estimate what an error would cost, we’d also need the quantities scheduled and the day-ahead and real-time prices for those hours."),
        ui.div(
            ui.div(ui.h3("Raw data for 2005–2007"),
                   ui.p("The original load file contains 26,280 hourly readings, including repeated clock hours." + (" The weather file contains the corresponding observations from 28 stations." if HAS_WEATHER else ""))),
            ui.div(ui.download_link("load_csv", "Hourly load (CSV) ↓"),
                   ui.download_link("weather_zip", "Station weather (ZIP) ↓") if HAS_WEATHER else None, class_="downloads"),
            class_="end",
        ),
        id="forecast",
    )


app_ui = ui.page_fluid(
    ui.include_css(ROOT / "www/style.css"),
    ui.div(
        ui.HTML('<header><div class="wrap"><a class="brand" href="#top">Story 7</a><nav><a href="#attention">Language</a><a href="#tables">Tables</a><a href="#case">Peak demand</a><a href="#history">Data</a><a href="#forecast">Results</a></nav><span class="by">Dan Yawitz &nbsp; / &nbsp; DATA 608</span></div></header>'),
        t.main(
            language(), tables(), demand(), history(), results(),
            ui.HTML('<footer>Dan Yawitz &nbsp; / &nbsp; DATA 608 &nbsp; · &nbsp; Data from the supplied load and weather challenge. &nbsp; Further reading &nbsp; <a href="https://ferc.gov/understanding-energy-markets">FERC on energy markets</a> &nbsp; · &nbsp; <a href="https://poloclub.github.io/transformer-explainer/">Transformer Explainer</a> &nbsp; · &nbsp; <a href="https://www.width.ai/post/time-series-analysis-with-python-and-tabpfn">Width.ai</a> &nbsp; · &nbsp; <a href="https://www.nature.com/articles/s41586-024-08328-6">TabPFN paper</a> &nbsp; · &nbsp; <a href="https://huggingface.co/Prior-Labs/TabPFN-v2-clf">TabPFN v2</a></footer>'),
            class_="wrap", id="top",
        ),
        id="peak",
    ),
    title=TITLE,
)
