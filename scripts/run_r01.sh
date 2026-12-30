#!/usr/bin/env bash
# Run or resume the full R01 study from the repository root.
set -euo pipefail

mkdir -p runs
nvidia-smi

# Put the coordinator on GPU 1 alongside the first scoring worker.
CUDA_VISIBLE_DEVICES=1,0 OMP_NUM_THREADS=4 \
    conda run --no-capture-output -n zfsq python -u -m scripts.sweep \
    runs/r01/study \
    --seconds 36000 \
    --device cuda \
    --workers 2 \
    --batch-size 12 \
    --seed 0 \
    --draws 2 \
    2>&1 | tee -a runs/r01.log
