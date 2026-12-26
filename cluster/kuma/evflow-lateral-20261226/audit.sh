#!/bin/bash -l
#SBATCH --job-name=s14-pair-audit
#SBATCH --account=master
#SBATCH --qos=academic
#SBATCH --partition=mig12gb,mig24gb,l40s
#SBATCH --cpus-per-task=4
#SBATCH --mem=18G
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --exclude=kl001,kl013
set -eo pipefail
cd /scratch/$USER/evflow-lateral-20261226/code
source /scratch/$USER/evflow-kuma-tools/env.sh
export EVFLOW_DATA="$HOME/evflow-data" PYTHONPATH="$PWD"
"$BENCHMARK_PYTHON" -B -u cluster/kuma/evflow-lateral-20261226/pair_audit.py
cat ../pair-audit.csv
