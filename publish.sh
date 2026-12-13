#!/bin/bash
set -eu
cd "$(dirname "$0")"

exec rsconnect deploy shiny --name cloud --python .venv-app/bin/python \
    --requirements-file requirements.txt --exclude '*' . \
    app.py charts.py layout.py story.py views.py www/style.css \
    assets/load.csv assets/metrics.json assets/predictions.csv
