#!/bin/bash
# Run the paper's proposed text distillation methods.
#
# This script runs all four distillation methods at multiple stringency levels
# and evaluates ATE estimation quality.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

echo "Running treatment leakage text distillation evaluation..."
python3 method/run_experiments.py scoring/method_outputs.json
bash scripts/evaluate.sh scoring/method_outputs.json scoring/scores.json

echo "Done. Results in scoring/scores.json"
