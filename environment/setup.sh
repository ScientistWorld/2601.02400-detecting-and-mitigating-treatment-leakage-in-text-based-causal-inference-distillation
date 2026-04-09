#!/bin/bash
# Install Python packages into the container overlay.
set -e

uv pip install --system \
    numpy scipy scikit-learn pandas python-dateutil tqdm threadpoolctl
