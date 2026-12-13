#!/bin/bash
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
    uv venv --no-project --python 3.11 .venv
fi
uv pip install --python .venv/bin/python -r requirements-training.txt
model=tabpfn-v2-classifier-v2_default.ckpt
path="data/model_cache/$model"
if [ -z "${TABPFN_V2_CHECKPOINT:-}" ] && [ ! -f "$path" ]; then
    mkdir -p data/model_cache
    curl -fL --retry 2 "https://huggingface.co/Prior-Labs/TabPFN-v2-clf/resolve/main/$model" -o "$path.part"
    echo "cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49  $path.part" | shasum -a 256 -c -
    mv "$path.part" "$path"
fi
