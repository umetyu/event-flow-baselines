#!/bin/bash -l
#SBATCH --job-name=evflow-eval
#SBATCH --partition=l40s
#SBATCH --account=master
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

# Evaluate runs on evaluation suites and refresh the result tables. From the repository root:
#   sbatch --export=ALL,SUITES="mvsec_dt1 mvsec_dt4",RUNS="step2" cluster/eval.sbatch
# RUNS: run ids, run names or experiment names (wildcards allowed); empty = every run in mlruns/.
# MODELS: model classes to keep, or "core" for the six models of the study; empty = all.
# Add REFERENCE=1 to compare the MVSEC AEE with Table 1 of the paper.
# STRIDE=n scores only every n-th ground-truth map (to compare with strided optimizer runs).
# FLOW_DT_REF=s (seconds) rescales the output by dt_input / s (time-surface diagnostic, separate suite).
# CHECKPOINTS="all" (or names such as "epoch_0002 val_best") evaluates intermediate weights (step 5b).
# RESULTS_DIR=dir keeps the evaluation apart from the main tables (dir/inference, dir/runs.csv), e.g. for
# the magnitude / direction diagnostics (cluster/submit_diag.sh).
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source "/scratch/$USER/evflow-kuma-tools/env.sh"
set -u
: "${SUITES:?Set SUITES, e.g. SUITES=\"mvsec_dt1 mvsec_dt4\"}"
export EVFLOW_EVAL_STRIDE="${STRIDE:-1}"
export EVFLOW_FLOW_DT_REF="${FLOW_DT_REF:-0}"
export CUDA_MODULE_LOADING=EAGER
export CUDA_CACHE_PATH="${TMPDIR:-/tmp}/evflow-$SLURM_JOB_ID/cache"
export PYTORCH_KERNEL_CACHE_PATH="${TMPDIR:-/tmp}/evflow-$SLURM_JOB_ID/torch"
mkdir -p "$CUDA_CACHE_PATH" "$PYTORCH_KERNEL_CACHE_PATH"
nvidia-smi
"$BENCHMARK_PYTHON" -B -u test_interpolation.py cuda
"$BENCHMARK_PYTHON" -B -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0)); assert torch.cuda.is_available()'
# Use the original model saved on strict improvement of training loss.
unset CHECKPOINTS EVFLOW_CHECKPOINT
test -n "$(find "$EVFLOW_MLRUNS" -path '*/artifacts/model/data/model.pth' -size +0c -print -quit)"
status=0
set -f  # checkpoint patterns such as epoch_000? must reach evaluate.py unexpanded
# shellcheck disable=SC2086
"$BENCHMARK_PYTHON" -u experiments/evaluate.py --suites $SUITES --runs ${RUNS:-} --models ${MODELS:-} \
    ${CHECKPOINTS:+--checkpoints $CHECKPOINTS} ${RESULTS_DIR:+--path_results "$RESULTS_DIR/inference/"} \
    --path_mlflow "$EVFLOW_MLRUNS" || status=$?
# shellcheck disable=SC2086
# the tables always cover every run, so that jobs for different runs do not overwrite each other's rows
"$BENCHMARK_PYTHON" experiments/collect.py --path_mlflow "$EVFLOW_MLRUNS" ${REFERENCE:+--reference} \
    ${RESULTS_DIR:+--path_results "$RESULTS_DIR/inference/" --out "$RESULTS_DIR"}
exit $status
