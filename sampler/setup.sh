#!/usr/bin/env bash
set -e; cd "$(dirname "$0")"
[ -d _src ] || git clone --depth 1 https://github.com/Stability-AI/stable-audio-3 _src
[ -d sa3 ] || cp -r _src/optimized/tflite sa3
[ -d venv ] || python3 -m venv venv
venv/bin/pip install -r sa3/requirements.txt scipy transformers
venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
echo "Done. Run: venv/bin/python sampler.py   (the first run downloads about 4 GB of models)"
