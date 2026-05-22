#!/bin/bash
# Run baseline methods for comparison.
#
# Baselines:
# 1. No adjustment: ATE estimated from observed confounders X only
# 2. No distillation: Using full text W without treatment leakage removal
#
# Usage:
#   bash scripts/baseline.sh

set -e

cd /home/user

echo "Running method pipeline; baseline rows are included in scoring/scores.json..."
python3 method/run_experiments.py scoring/method_outputs.json
bash scripts/evaluate.sh scoring/method_outputs.json scoring/scores.json

echo "Done."
