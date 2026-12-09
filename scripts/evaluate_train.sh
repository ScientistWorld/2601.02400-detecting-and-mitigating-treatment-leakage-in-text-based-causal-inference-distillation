#!/bin/bash
# Visible (train) evaluation: no arguments. Generates the visible studies from
# the public generator, runs the method on disk (scripts/method.sh) on them,
# and writes scoring/scores_train.json in the same format as the hidden test.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 eval/train/evaluate.py
