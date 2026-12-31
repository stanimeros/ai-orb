#!/bin/sh
# Everything stays in this folder: a Python venv and node_modules.
set -e
cd "$(dirname "$0")"
command -v ffmpeg >/dev/null || { echo "ffmpeg is missing (brew install ffmpeg)" >&2; exit 1; }
if command -v uv >/dev/null; then
  [ -d .venv ] || uv venv -q --python 3.12 .venv
  uv pip install -q --python .venv/bin/python -r requirements.txt
else
  [ -d .venv ] || python3 -m venv .venv
  .venv/bin/pip install -q -r requirements.txt
fi
.venv/bin/python -m playwright install chromium >/dev/null
cd web && npm ci --silent && npx vite build --logLevel warn
echo "Ready. Simulator: ./orb sim   Compositor: ./orb --help"
