#!/bin/bash
# Job script for compute node submission.
# CPU-only job (numpy/sklearn computation).

set -e

cd /home/user

# Configuration
export N_BATCHES=${N_BATCHES:-20}
export N_INSTANCES=${N_INSTANCES:-3000}

echo "=========================================="
echo "Treatment Leakage Evaluation Job"
echo "=========================================="
echo "N_BATCHES: $N_BATCHES"
echo "N_INSTANCES: $N_INSTANCES"
echo "Start time: $(date)"

# Run the full evaluation
python method/evaluate_main.py scoring/scores.json

echo "=========================================="
echo "Job complete!"
echo "End time: $(date)"
echo "=========================================="
