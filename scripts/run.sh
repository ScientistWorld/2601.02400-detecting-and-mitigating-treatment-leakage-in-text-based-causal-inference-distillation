#!/bin/bash
set -e
set -o pipefail

# Compute-node job for the train/test evaluation split. The method artifact is
# already frozen in scoring/method_outputs.json; this job only scores it.

cd /home/user

PYBIN=${PYBIN:-/usr/local/bin/python3}

echo "=========================================="
echo "Treatment Leakage Train/Test Scoring Job"
echo "=========================================="
echo "Start time: $(date)"

echo "Testing evaluator imports..."
"$PYBIN" -c "import json, math; print('Evaluator imports OK')"

echo "Running visible train-slice evaluation..."
bash scripts/evaluate_train.sh scoring/method_outputs.json scoring/scores_train.json \
  2>&1 | tee scoring/stdout_train.log

echo "Running held-out test-slice evaluation..."
bash scripts/evaluate_test.sh scoring/method_outputs.json scoring/scores_test.json \
  2>&1 | tee scoring/stdout_test.log

echo "Validating train/test scoring files..."
"$PYBIN" validate.py --reference-only
"$PYBIN" - <<'PY'
import json
from pathlib import Path
from validate import validate_scores

reference = json.loads(Path("scoring/reference.json").read_text())
for name in ["scores_train.json", "scores_test.json"]:
    path = Path("scoring") / name
    scores = json.loads(path.read_text())
    errors = validate_scores(scores, reference)
    if errors:
        raise SystemExit(f"{name} validation failed:\n" + "\n".join(errors))
    print(f"{name} validation OK")
PY

echo "End time: $(date)"
