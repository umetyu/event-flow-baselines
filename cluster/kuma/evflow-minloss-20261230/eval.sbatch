#!/bin/bash -l
set -eo pipefail
umask 077
P="$SLURM_SUBMIT_DIR"
i=${SLURM_ARRAY_TASK_ID:-${1:-}}
read -r tag batch name train_id < <(sed -n "$((i+1))p" "$P/runs.tsv")
cd "/scratch/$USER/$batch/code"
export EVFLOW_DATA="$HOME/evflow-data"
export EVFLOW_MLRUNS="/scratch/$USER/$batch/runs/$name/mlruns"
export MLFLOW_TRACKING_URI="file://$EVFLOW_MLRUNS"
source /scratch/$USER/evflow-kuma-tools/env.sh
unset EVFLOW_CHECKPOINT CHECKPOINTS EVFLOW_DUMP MLFLOW_RUN_ID CONFIG
export EVFLOW_EVAL_STRIDE=1 EVFLOW_FLOW_DT_REF=0 CUDA_MODULE_LOADING=EAGER
export CUDA_CACHE_PATH="${TMPDIR:-/tmp}/evflow-$SLURM_JOB_ID/cache"
export PYTORCH_KERNEL_CACHE_PATH="${TMPDIR:-/tmp}/evflow-$SLURM_JOB_ID/torch"
mkdir -p "$CUDA_CACHE_PATH" "$PYTORCH_KERNEL_CACHE_PATH"
"$BENCHMARK_PYTHON" -B -u test_interpolation.py cuda
"$BENCHMARK_PYTHON" -B -u "$P/score.py" "$i"
