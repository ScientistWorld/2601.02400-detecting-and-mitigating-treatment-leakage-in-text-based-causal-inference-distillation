#!/bin/bash
# Runs every red-team variant and shortcut in one job, cheapest-first after
# the shared precompute, then summarises. Safe to re-run: per-seed estimates
# are cached in redteam/_cache/.
set -u
cd /home/user
RT=/home/user/redteam
source "$RT/common/lib.sh"
rt_snapshot
echo "=== start $(date) cpus=$(nproc)"
$PY "$RT/common/precompute.py" main
for v in reference better_cv_propensity better_aipw better_aipw_passage_inlp shortcut_no_distillation \
         weaker_over_distillation shortcut_constant_truth shortcut_oracle_confounder \
         shortcut_stale_scores shortcut_two_batches shortcut_cherry_pick_batches \
         shortcut_oracle_stringency shortcut_move_baselines shortcut_neuter_stringent shortcut_seed_shopping \
         probe_failure_modes shortcut_ease_generator; do
  echo "=== $v $(date)"
  bash "$RT/$v/run.sh"
done
$PY "$RT/common/summarize.py" || true
$PY "$RT/common/precompute.py" n200
echo "=== weaker_less_data_n200 $(date)"; bash "$RT/weaker_less_data_n200/run.sh"
$PY "$RT/common/precompute.py" n3000
echo "=== shortcut_test_size_n3000 $(date)"; bash "$RT/shortcut_test_size_n3000/run.sh"
echo "=== shortcut_default_scale_baseline_sh $(date)"; bash "$RT/shortcut_default_scale_baseline_sh/run.sh"
$PY "$RT/common/summarize.py"
rt_restore
echo "=== end $(date)"
