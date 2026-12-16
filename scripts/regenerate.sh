#!/usr/bin/env bash
# Regenerate every evidence file from scratch: data, models, evaluation, scenarios, screenshots, tests, manifest.
# Usage: ./scripts/regenerate.sh            (run from the project root with the virtual environment active)
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"

"$PY" -m src.pipeline
"$PY" scripts/capture_screenshots.py
"$PY" -m src.pipeline --manifest
"$PY" -m pytest -q -p no:cacheprovider 2>&1 | tee outputs/test_results.txt
"$PY" -m src.pipeline --manifest
echo "Done. Evidence in outputs/ and screenshots/."
