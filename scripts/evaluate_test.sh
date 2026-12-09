#!/bin/bash
# Hidden-test evaluation: no arguments. Generates the hidden studies inside
# eval/test/, runs the method on disk (scripts/method.sh) on them, and writes
# every scored number to scoring/scores_test.json. A failed run is written
# with the worst value of every scored metric.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 eval/test/evaluate.py
