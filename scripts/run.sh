#!/bin/bash
# Job script for compute node submission.
# This is a CPU-only job (numpy/sklearn computation).

set -e

cd /home/user

echo "=========================================="
echo "Treatment Leakage Evaluation Job"
echo "=========================================="
echo "Start time: $(date)"

# Run the full evaluation
python method/evaluate_main.py scoring/scores.json

echo "=========================================="
echo "Job complete!"
echo "End time: $(date)"
echo "=========================================="
