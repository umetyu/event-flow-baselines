#!/bin/bash -l
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source /scratch/$USER/evflow-kuma-tools/env.sh
export CUDA_MODULE_LOADING=EAGER
export CUDA_CACHE_PATH="${TMPDIR:-/tmp}/evflow-$SLURM_JOB_ID/cache"
export PYTORCH_KERNEL_CACHE_PATH="${TMPDIR:-/tmp}/evflow-$SLURM_JOB_ID/torch"
mkdir -p "$CUDA_CACHE_PATH" "$PYTORCH_KERNEL_CACHE_PATH"
"$BENCHMARK_PYTHON" -B -u test_interpolation.py cuda
TRACE_DEVICE=cuda TRACE_REAL=1 "$BENCHMARK_PYTHON" -B -u -m unittest -v tests.test_hebbian tests.test_trace_fusion tests.test_lagged_spatial
