#!/bin/bash -l
#SBATCH --job-name=depth-gt-s18
#SBATCH --account=master
#SBATCH --qos=academic
#SBATCH --partition=mig12gb,mig24gb,l40s
#SBATCH --cpus-per-task=4
#SBATCH --mem=22G
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --exclude=kl001,kl013
set -eo pipefail
umask 077
P=/scratch/$USER/evflow-angular-20261227
cd "$P/code"
export EVFLOW_DATA="$HOME/evflow-data"
source /scratch/$USER/evflow-kuma-tools/env.sh
export DEPTH_STAGE=s18 PYTHONPATH="$PWD" DEPTH_EPOCH="${1:?epoch}"
export DEPTH_OUTPUT="$P/gt-$SLURM_JOB_ID"
export CUDA_CACHE_PATH="${TMPDIR:-/tmp}/evflow-$SLURM_JOB_ID/cache"
export PYTORCH_KERNEL_CACHE_PATH="${TMPDIR:-/tmp}/evflow-$SLURM_JOB_ID/torch"
mkdir -p "$CUDA_CACHE_PATH" "$PYTORCH_KERNEL_CACHE_PATH" "$DEPTH_OUTPUT"
ln -s "/scratch/$USER/evflow-acc13-20261224/depth_gt/if1_gt10.npz" "$DEPTH_OUTPUT/if1_gt10.npz"
test -s "$DEPTH_OUTPUT/if1_gt10.npz"
"$BENCHMARK_PYTHON" -B -u analysis/depth/s15/extract.py
cd "$DEPTH_OUTPUT"
"$BENCHMARK_PYTHON" -B -u "$P/code/analysis/depth/s11/metrics_gt.py" .
echo "GT_OK $DEPTH_EPOCH"
