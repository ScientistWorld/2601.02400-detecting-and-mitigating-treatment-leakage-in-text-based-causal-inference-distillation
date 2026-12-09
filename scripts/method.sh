#!/bin/bash
# Method entry point called by the evaluators (train and hidden test):
#
#   bash scripts/method.sh INPUT_DIR OUTPUT_JSON
#
# INPUT_DIR holds manifest.json and one <batch_id>.npz per batch (format in
# briefing/evaluation.md). The method must write OUTPUT_JSON as
#   {"estimates": {"<batch_id>": {"ate": <float>, "named": {<name>: <float>}}}}
# where "ate" is the ranked estimate and "named" (optional) are diagnostics.
#
# Reference method: the paper's similarity-based passage distiller at moderate
# stringency + IPW, with the four distillers' stringency sweep as diagnostics.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "$#" -ne 2 ]; then
  echo "usage: bash scripts/method.sh INPUT_DIR OUTPUT_JSON" >&2
  exit 2
fi
exec python3 method/estimate.py --input-dir "$1" --output "$2"
