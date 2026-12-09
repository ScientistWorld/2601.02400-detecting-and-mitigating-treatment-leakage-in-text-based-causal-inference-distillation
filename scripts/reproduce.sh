#!/bin/bash
# Reproduce the reference end to end (CPU only, no downloads needed):
#   1. visible studies  -> scoring/scores_train.json (+ copy scoring/scores.json)
#   2. hidden studies   -> scoring/scores_test.json
#   3. structural validation
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/evaluate.sh
bash scripts/evaluate_test.sh
python3 validate.py --post-design
