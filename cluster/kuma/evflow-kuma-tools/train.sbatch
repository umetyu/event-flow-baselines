#!/bin/bash -l
#SBATCH --job-name=evflow-train
#SBATCH --partition=l40s
#SBATCH --account=master
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x-%j.out

# Submit through cluster/submit_train.sh, which sets CONFIG and the job name.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source "/scratch/$USER/evflow-kuma-tools/env.sh"
set -u
: "${CONFIG:?Launch through cluster/submit_train.sh}"
nvidia-smi
"$BENCHMARK_PYTHON" -B -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0)); assert torch.cuda.is_available()'
echo "config: $CONFIG | commit: $(git rev-parse HEAD) | data: $EVFLOW_DATA"
# RESUME=<run name> continues that run in place up to N_EPOCHS (cluster/submit_extend.sh)
"$BENCHMARK_PYTHON" -u train_flow.py --config "$CONFIG" --path_mlflow "$EVFLOW_MLRUNS" \
    --run_name "$(basename "$CONFIG" .yml)" ${RESUME:+--resume "$RESUME"} ${N_EPOCHS:+--n_epochs "$N_EPOCHS"}

