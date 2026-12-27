#!/bin/bash -l
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source /scratch/$USER/evflow-kuma-tools/env.sh
export CUDA_MODULE_LOADING=EAGER
export CUDA_CACHE_PATH="${TMPDIR:-/tmp}/evflow-$SLURM_JOB_ID/cache"
export PYTORCH_KERNEL_CACHE_PATH="${TMPDIR:-/tmp}/evflow-$SLURM_JOB_ID/torch"
mkdir -p "$CUDA_CACHE_PATH" "$PYTORCH_KERNEL_CACHE_PATH"
"$BENCHMARK_PYTHON" -B -u test_interpolation.py cuda
"$BENCHMARK_PYTHON" -B -m unittest -v tests.test_lateral_depth tests.test_tied tests.test_angular
"$BENCHMARK_PYTHON" -B -u - <<'PYTEST'
from pathlib import Path
from check_lateral import probe
for name in Path('angular2.txt').read_text().splitlines():
    probe(name)
print('S18_OK')
PYTEST
