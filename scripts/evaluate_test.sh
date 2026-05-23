#!/bin/bash
# Evaluate the held-out test slice of method-produced ATE artifacts.
#
# Mirrors scripts/evaluate.sh: INPUT is the raw method artifact, OUTPUT is the
# score JSON. This script does not call method/ or run experiments.

set -e

cd /home/user

mkdir -p scoring

INPUT=${1:-scoring/method_outputs.json}
OUTPUT=${2:-scoring/scores_test.json}

if [ ! -f "$INPUT" ]; then
  echo "Missing $INPUT. Run scripts/method.sh first, or pass a raw output path." >&2
  exit 2
fi

python3 eval/test/evaluate.py --input "$INPUT" --output "$OUTPUT"

echo "Test-slice evaluation complete. Results in $OUTPUT"
