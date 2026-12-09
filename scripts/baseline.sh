#!/bin/bash
# Baselines through the same method interface, on the visible studies:
#   full_text - IPW adjusting for all text (no leakage handling)
#   no_text   - IPW adjusting for X only
# The evaluators also report both as fixed, evaluator-computed `_baselines`.
set -euo pipefail
cd "$(dirname "$0")/.."
for b in full_text no_text; do
  TL_PRIMARY=$b TL_DIAGNOSTICS=none python3 eval/train/evaluate.py \
    --output "scoring/baseline_${b}_train.json"
done
echo "Baseline scores in scoring/baseline_{full_text,no_text}_train.json"
