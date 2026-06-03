#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0 GB
# Estimated disk usage after generation: ~25 MB
#
# This paper-specific benchmark is generated locally and reproducibly.

set -euo pipefail

cd /home/user

mkdir -p data/downloads/synthetic_mil
if [ ! -f data/downloads/synthetic_mil/synthetic_mil.npz ]; then
  python -m data.synthetic_mil --output data/downloads/synthetic_mil/synthetic_mil.npz
fi
