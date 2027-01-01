#!/bin/bash -l
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source /scratch/$USER/evflow-kuma-tools/env.sh
export CUDA_MODULE_LOADING=EAGER
export CUDA_CACHE_PATH="${TMPDIR:-/tmp}/evflow-$SLURM_JOB_ID/cache"
export PYTORCH_KERNEL_CACHE_PATH="${TMPDIR:-/tmp}/evflow-$SLURM_JOB_ID/torch"
mkdir -p "$CUDA_CACHE_PATH" "$PYTORCH_KERNEL_CACHE_PATH"
"$BENCHMARK_PYTHON" -B -u test_interpolation.py cuda
export OMP_NUM_THREADS=1
"$BENCHMARK_PYTHON" -B -m unittest -v tests.test_affine_both tests.test_affine_retry tests.test_motion5 tests.test_conv_oja tests.test_tied
"$BENCHMARK_PYTHON" -B -u check_affine_retry.py --both
