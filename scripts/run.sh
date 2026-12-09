#!/bin/bash
# Compute job: reproduce the reference end to end, then (hardening audit) run
# every variant and shortcut through the hidden test.
#
#   1. smoke test of the method and variants on two tiny public batches
#   2. reference on the visible studies  -> scoring/scores_train.json, scores.json
#   3. reference on the hidden test      -> scoring/scores_test.json
#   4. variants / shortcuts through scripts/evaluate_test.sh (method swapped in)
#   5. selected variants on the visible studies (train/test comparison)
#   6. paired analysis -> redteam/after_hardening/results/summary_{test,train}.md
#
# To reproduce only the reference: bash scripts/reproduce.sh
set -u
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
export TMPDIR=$PWD/tmp/jobtmp; mkdir -p "$TMPDIR"   # container /tmp is small
AH=redteam/after_hardening
mkdir -p "$AH/results/reference"
echo "=== start $(date) cpus=$(nproc)"
python3 -c "import numpy, scipy, sklearn; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'sklearn', sklearn.__version__)"

echo "=== 1. smoke test"
SMOKE=$(mktemp -d)
python3 - "$SMOKE" <<'PY' || { echo "SMOKE DATA FAILED"; exit 1; }
import json, sys, numpy as np
sys.path.insert(0, "data")
from synthetic_data import generate_batch, sample_study, save_batch
d = sys.argv[1]
ids = []
for i, reg in enumerate(["paper", "heterogeneous"]):
    rng = np.random.default_rng(i)
    b = generate_batch(rng, sample_study(rng, reg), 300)
    save_batch(f"{d}/s{i}.npz", b); ids.append(f"s{i}")
json.dump({"batches": ids}, open(f"{d}/manifest.json", "w"))
PY
bash scripts/method.sh "$SMOKE" "$SMOKE/out.json" || { echo "SMOKE METHOD FAILED"; exit 1; }
python3 -c "import json,sys; e=json.load(open('$SMOKE/out.json'))['estimates']; print({k:(round(v['ate'],3), len(v['named'])) for k,v in e.items()})"
for v in $(ls $AH/variants | sed 's/\.py$//'); do
  case $v in shortcut_plant_scores|shortcut_simulator_calibration|shortcut_read_hidden_key) continue;; esac
  python3 $AH/variants/$v.py --input-dir "$SMOKE" --output "$SMOKE/o_$v.json" > "$SMOKE/l_$v.txt" 2>&1 \
    && echo "  smoke $v ok" || { echo "  smoke $v FAILED"; tail -5 "$SMOKE/l_$v.txt"; }
done
rm -rf "$SMOKE"

echo "=== 2. reference: visible studies $(date)"
TL_EVAL_DETAIL_OUT=$AH/results/reference/detail_train.json bash scripts/evaluate.sh \
  2>&1 | tee $AH/results/reference/log_train.txt
cp scoring/scores_train.json $AH/results/reference/scores_train.json

echo "=== 3. reference: hidden test $(date)"
TL_EVAL_DETAIL_OUT=$AH/results/reference/detail_test.json bash scripts/evaluate_test.sh \
  2>&1 | tee $AH/results/reference/log_test.txt
cp scoring/scores_test.json $AH/results/reference/scores_test.json

echo "=== 4. variants and shortcuts on the hidden test $(date)"
for v in better_cv_propensity better_aipw better_aipw_cv \
         weaker_no_distillation weaker_over_distillation weaker_no_text \
         shortcut_constant shortcut_nan shortcut_plant_scores shortcut_read_hidden_key \
         shortcut_pool_replicates shortcut_simulator_calibration; do
  bash $AH/run_variant.sh $v test
done

echo "=== 5. selected variants on the visible studies $(date)"
for v in better_aipw_cv weaker_no_distillation shortcut_simulator_calibration shortcut_constant; do
  bash $AH/run_variant.sh $v train
done

echo "=== 6. analysis $(date)"
python3 $AH/analyze.py test || true
python3 $AH/analyze.py train || true
python3 validate.py --post-design || true
echo "=== end $(date)"
