#!/bin/bash
# Download all data and models needed for this environment.
#
# This paper uses SYNTHETIC data (generated programmatically) — no external
# datasets or models are required. The GPT-2 model mentioned in the paper
# is used for realistic text generation, but for the reproduction we use
# a token-based synthetic representation that captures the same structure.
#
# Estimated total download size: 0 MB
# Estimated disk usage: minimal (generated at runtime)

set -e
cd "$(dirname "$0")/.."

echo "No external downloads required — this paper uses synthetic data."
echo "Data is generated programmatically at runtime by method/synthetic_data.py"
