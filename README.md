# How do transformer models perform on tabular numeric data?

This Python Shiny story uses the same grammar example to explain attention in text and in tables. It then compares peak-hour electricity demand forecasts from TabPFN and XGBoost in the context of day-ahead electricity markets. Python Shiny handles the controls, calculations, charts and downloads. Each browser session has its own filters and selected day. Sessions share the saved model predictions.

Deployed to: https://yawitzd-data608-story7.share.connect.posit.cloud/

## Start the app

Run `bash run.sh` from this directory. First launch uses uv to create `.venv-app` with Python 3.11 and install `requirements.txt`. Shiny is the only direct runtime dependency. Startup reads the files in `assets/` and `www/`. It never fits a model or downloads weights.

Edit the narrative and controls in `layout.py`, the reactive server in `app.py`, and the calculations in `story.py`. The tables and charts live in `views.py` and `charts.py`. Styles live in `www/style.css`. Restart Shiny after edits. The interactive dashboard requires a running Shiny session.

## Deploy

After the first local launch, run `bash publish.sh` with the `cloud` account configured in rsconnect. This uses Python 3.11 from `.venv-app` and explicitly selects the files to publish. Avoid running `rsconnect deploy shiny .` directly. Its default bundle includes the local data and model cache even when Git ignores them.

The app reads historical demand from `assets/load.csv`, hourly model probabilities from `assets/predictions.csv` and aggregate results and holidays from `assets/metrics.json`. Both scenarios are available without the original weather observations.

## Local data

The local training workflow uses the following files outside Git. The temperature filter, hourly temperatures and station download appear when both original weather and hourly history are present.

| Folder | Contents |
| --- | --- |
| `data/training/` | Original `load_hist_data.csv` and `weather_data.csv` |
| `data/results/` | Hourly history, per-scenario predictions and checksum metadata |
| `data/model_cache/` | TabPFN v2 classifier checkpoint |

## Train or refresh predictions

Run these commands from Story7 when rebuilding the results.

```bash
bash setup.sh
.venv/bin/python forecast.py --model xgb
.venv/bin/python forecast.py --model tabpfn
.venv/bin/python export_results.py
```

Training uses `.venv` and `requirements-training.txt`. Setup downloads and verifies the [TabPFN v2 checkpoint](https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/main/tabpfn-v2-classifier-v2_default.ckpt) if missing. Set `TABPFN_V2_CHECKPOINT` to use an existing checkpoint elsewhere.

Each model reuses predictions when the input, model and output checksums match. Use `--check` to validate without fitting, `--scenario prior` or `--scenario observed` to select one scenario, and `--force` to refit. Keep each prediction CSV with its companion JSON and `history.csv`.

Run `.venv/bin/python export_results.py` to refresh the three dashboard files from verified cached results without fitting models.

Run `.venv/bin/python -m unittest test_story test_cache` for the data and model checks. Run `.venv-app/bin/python -m unittest test_dashboard` for the Shiny views and filters.

## How to read the test

The exploration notebook supplied the split and matched-context design. Both classifiers see 40 complete dates spaced evenly across 2005–06. The 729-day XGBoost result shows what more training history buys. Compare the two 40-day rows to assess model choice. A single subsample and a single holdout year limit how broadly the result applies. The paired seven-day block interval measures variation across test dates, conditional on the fitted models.

In each scenario the two classifiers receive the same 16 columns. The observed-weather scenario uses measured temperatures for the entire target day. The prior-day scenario uses yesterday's temperatures as a proxy for a forecast. Neither uses target-day load as an input. A calendar reference estimates peak frequency by month and day type. Each binary classifier's odds are normalized across the available clock hours. The primary score is the daily sum of squared differences between probabilities and the one-hot peak indicator, averaged across 2007. Lower is better.

Only one anonymized load series is available. No building categories or load unit are supplied. A repeated local hour is collapsed before scoring and ties go to the earliest maximum. The load download preserves all original 2005–07 rows.

The default prior-day scenario uses the entire previous day, including readings that may arrive after the bidding deadline. Assessing a real bid would require archived forecasts, hourly prices and scheduled quantities.

## Similarity weights

The Results section applies the four-day illustration’s voting rule to the same 40 historical dates as the matched models. Each day votes for its own peak hour. The five settings change the penalty for a 10°F difference in daily mean temperature and for a mismatch between a workday and a day off. Votes are normalized over the recorded hours of each test date. The weather switch selects the corresponding historical and test temperatures. The separate voting experiment leaves the two classifiers unchanged.

## References

The interactive attention example draws on [Transformer Explainer](https://poloclub.github.io/transformer-explainer/). The tabular approach draws on [Width.ai](https://www.width.ai/post/time-series-analysis-with-python-and-tabpfn). Here the target is peak-hour classification. The toy attention weights are illustrative and independent of the real classifier.
