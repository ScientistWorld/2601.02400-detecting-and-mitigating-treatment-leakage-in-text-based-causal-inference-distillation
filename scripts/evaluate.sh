#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script evaluates raw artifacts produced by scripts/method.sh.
# It intentionally does not import from method/.
#
# OUTPUT CONTRACT: This script writes scoring/scores.json containing
# a JSON dict nested by experiment. Experiment and metric names match
# the keys in scoring/reference.json.

set -e

cd /home/user

mkdir -p scoring

INPUT=${1:-scoring/method_outputs.json}
OUTPUT=${2:-scoring/scores.json}

if [ ! -f "$INPUT" ]; then
  echo "Missing $INPUT. Run scripts/method.sh first, or pass a raw output path." >&2
  exit 2
fi

python3 eval/evaluate_scores.py --input "$INPUT" --output "$OUTPUT"

echo "Evaluation complete. Results in scoring/scores.json"
