#!/bin/bash
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv-app/bin/shiny ]; then
    if [ ! -x .venv-app/bin/python ]; then
        uv venv --no-project --python 3.11 .venv-app
    fi
    uv pip install --python .venv-app/bin/python -r requirements.txt
fi
exec .venv-app/bin/shiny run --launch-browser app.py
