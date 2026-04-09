#!/bin/bash
# Job script for compute node submission.
# CPU-only, memory-optimized.
#
# Usage:
#   N_BATCHES=5 N_INSTANCES=500 bash scripts/run.sh
#
# Defaults: N_BATCHES=10, N_INSTANCES=1000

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

# Verify python is available
echo "Python version:"
/usr/local/bin/python3 --version || echo "Python3 not found!"

# Run the evaluation
echo "Running evaluation..."
/usr/local/bin/python3 method/evaluate_main.py scoring/scores.json
RESULT=$?

echo "=========================================="
echo "Job complete (exit code: $RESULT)"
echo "End time: $(date)"
echo "=========================================="

exit $RESULT
