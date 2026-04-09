#!/bin/bash
# Job script for compute node submission.
# CPU-only, memory-optimized.

set -e

cd /home/user

# Configuration - small by default, override via env
export N_BATCHES=${N_BATCHES:-10}
export N_INSTANCES=${N_INSTANCES:-1000}

echo "=========================================="
echo "Treatment Leakage Evaluation Job"
echo "=========================================="
echo "N_BATCHES: $N_BATCHES"
echo "N_INSTANCES: $N_INSTANCES"
echo "Start time: $(date)"

python method/evaluate_main.py scoring/scores.json

echo "=========================================="
echo "Job complete!"
echo "End time: $(date)"
