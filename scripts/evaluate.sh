#!/bin/bash
# Standard evaluation of the method on disk on the visible studies.
# Writes scoring/scores_train.json and a copy at scoring/scores.json.
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
echo "Evaluation complete. Results in scoring/scores.json"
