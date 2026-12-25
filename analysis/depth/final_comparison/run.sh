#!/bin/bash -l
set -eo pipefail
umask 077
D=$SLURM_SUBMIT_DIR
cd /scratch/$USER/evflow-depthgn-20261224/code
export EVFLOW_DATA="$HOME/evflow-data"
source /scratch/$USER/evflow-kuma-tools/env.sh
export PYTHONPATH="$PWD"
export CUDA_CACHE_PATH="${TMPDIR:-/tmp}/evflow-$SLURM_JOB_ID/cache"
export PYTORCH_KERNEL_CACHE_PATH="${TMPDIR:-/tmp}/evflow-$SLURM_JOB_ID/torch"
mkdir -p "$CUDA_CACHE_PATH" "$PYTORCH_KERNEL_CACHE_PATH"
"$BENCHMARK_PYTHON" -B -u "$D/sample.py"
