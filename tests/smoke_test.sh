#!/usr/bin/env bash
# Runs the whole pipeline offline with the fake LLM. Takes ~1-2 minutes, costs nothing.
set -e
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore
rm -rf runs/smoke
python -m cg grid --models models.example.json --n 24 --scenarios 20 --budget 100 --out runs/smoke
python -m cg run --run runs/smoke --mock
python -m cg estimate --run runs/smoke --boot 10
python -m cg train --run runs/smoke --seeds 1
python -m cg mitigate --run runs/smoke --n-test 3 --mock
python -m cg tables --run runs/smoke
python -m cg summary --run runs/smoke > /dev/null
echo "Smoke test passed (mock numbers are NOT results)."
