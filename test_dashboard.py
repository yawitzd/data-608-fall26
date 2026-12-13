import unittest
from datetime import date

import app
import story
import views


class DashboardTests(unittest.TestCase):
    def test_ui(self):
        page = str(app.app_ui)
        for control in ("focus", "scenario", "month", "day", "load_csv"):
            self.assertIn(f'id="{control}"', page)
        for control in ("band", "weather_zip"):
            self.assertEqual(f'id="{control}"' in page, story.HAS_WEATHER)

    def test_attention(self):
        self.assertEqual(story.agreement(False, 20)[2], "is")
        self.assertEqual(story.agreement(True, 20)[2], "are")
        self.assertEqual(story.agreement(True, 50)[2], "is / are")
        self.assertEqual(story.agreement(True, 80)[2], "is")
        weights, votes = story.attention(78, 0, 0, 0)
        self.assertEqual(weights, [.25] * 4)
        self.assertEqual(votes, {8: .25, 18: .5, 21: .25})

    def test_history(self):
        days = list(app.train.values())
        self.assertEqual(len(days), 730)
        self.assertEqual(len(story.filter_days(days, 7, "all")), 62)
        self.assertEqual(str(views.heatmap(days, 7)).count('class="cell"'), 288)
        if story.HAS_WEATHER:
            self.assertIn("No days match", str(views.explore(story.filter_days(days, 1, "hot"))))
        short = next(d for d in days if None in d.load)
        self.assertIn("missing", str(views.raw(short)))

    def test_discussion(self):
        for scenario, gain, probability, cost in [("prior", "11.8", "25.0%", 25), ("observed", "9.3", "31.1%", 23)]:
            result = app.forecasts[scenario]
            self.assertIn(f"{gain} percentage points", story.sample_discussion(app.test, result))
            self.assertIn(probability, story.peak_probability(app.test, result))
            self.assertIn(f"cost {cost} correct picks", str(views.weight_comparison(scenario, result)))

    def test_weather_scenarios(self):
        for scenario, worst in [("prior", date(2007, 7, 24)), ("observed", date(2007, 6, 7))]:
            result = app.forecasts[scenario]
            self.assertEqual(story.worst_day(app.test, result["predictions"]["full"]), worst)
            self.assertIn("TabPFN v2", str(views.scoreboard(scenario, result)))
            i = next(i for i, day in enumerate(app.test) if None in day.load)
            chart = views.forecast_day(app.test[i], {k: v[i] for k, v in result["predictions"].items()})
            self.assertIn("absent", str(chart))
            self.assertNotIn("None%", str(chart))
