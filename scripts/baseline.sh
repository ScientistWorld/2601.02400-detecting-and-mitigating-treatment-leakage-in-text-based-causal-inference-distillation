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

echo "Running baseline evaluation..."
python3 -c "
import sys
sys.path.insert(0, 'method')
from evaluate_main import run_experiment
import json

results = {}

# No adjustment baseline
print('Running: no_adjustment...')
bias_na, sd_na, rmse_na = run_experiment('none', 0.0, n_batches=50, use_text=False)
results['no_adjustment'] = {'bias': round(bias_na, 3), 'sd': round(sd_na, 3), 'rmse': round(rmse_na, 3)}
print(f'  bias={bias_na:.3f}, sd={sd_na:.3f}, rmse={rmse_na:.3f}')

# No distillation baseline
print('Running: no_distillation...')
bias_nd, sd_nd, rmse_nd = run_experiment('none', 0.0, n_batches=50, use_text=True)
results['no_distillation'] = {'bias': round(bias_nd, 3), 'sd': round(sd_nd, 3), 'rmse': round(rmse_nd, 3)}
print(f'  bias={bias_nd:.3f}, sd={sd_nd:.3f}, rmse={rmse_nd:.3f}')

# Load existing scores and update
import os
scores_path = 'scoring/scores.json'
if os.path.exists(scores_path):
    with open(scores_path) as f:
        scores = json.load(f)
else:
    scores = {}

# Add baseline results to each experiment
for exp_name in scores:
    if 'results' in scores[exp_name]:
        for method_name, method_results in results.items():
            scores[exp_name]['results'][method_name] = method_results

with open(scores_path, 'w') as f:
    json.dump(scores, f, indent=2)

print('Baseline evaluation complete.')
"

echo "Done."
