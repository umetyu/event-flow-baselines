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
"$BENCHMARK_PYTHON" -B -m unittest -v tests.test_hebb_pool tests.test_conv_oja tests.test_tied tests.test_motion5
"$BENCHMARK_PYTHON" -B -u - <<'PYTHON'
from pathlib import Path
from check_motion5 import probe
names = Path('hebb_pool.txt').read_text().splitlines()
assert len(set(names)) == len(names) == 5
for name in names:
    probe(name)
print('S26_OK')
PYTHON
