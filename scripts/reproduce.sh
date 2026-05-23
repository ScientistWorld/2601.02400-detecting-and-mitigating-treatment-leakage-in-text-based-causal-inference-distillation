#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script:
# 1. Generates synthetic data (done programmatically, no download needed)
# 2. Runs all four distillation methods at multiple stringency levels
# 3. Computes ATE estimates using IPW
# 4. Evaluates bias, SD, and RMSE against ground truth
# 5. Writes results to scoring/scores.json
#
# Assumes:
#   - Container is built
#   - Data is generated at runtime (no download needed)
#   - Working directory is /home/user

set -e

cd /home/user

echo "=========================================="
echo "Treatment Leakage Reproduction Pipeline"
echo "=========================================="

# Run the full method and evaluation pipeline.
echo ""
echo "[1/1] Running text distillation evaluation..."
bash scripts/method.sh
python3 validate.py --compare

echo ""
echo "=========================================="
echo "Reproduction complete!"
echo "Results: scoring/scores.json"
echo "Reference: scoring/reference.json"
echo ""
echo "To compare:"
echo "  python validate.py --compare"
echo "=========================================="
