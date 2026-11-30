#!/bin/bash
# Continue finished runs in place, e.g. from 100 to 200 epochs, from the repository root:
#   bash cluster/submit_extend.sh 200 s6_evflownet-tsn_w1000_seed0 [more run names]
# The run keeps its MLflow id and metrics (the next epoch follows the last one). Runs trained with the
# full state (last_state.pth, step 6 on) continue exactly with their optimizer moments; older runs restart
# from their last epoch checkpoint with a new optimizer state (warning in the log).
# Afterwards the same evaluations as in cluster/submit_step5.sh run again on the new weights.
set -eo pipefail
source cluster/env.sh
set -u
n_epochs="${1:?Usage: bash cluster/submit_extend.sh N_EPOCHS RUN_NAME...}"
shift
[[ $# -gt 0 ]] || { echo "Usage: bash cluster/submit_extend.sh N_EPOCHS RUN_NAME..." >&2; exit 2; }
# 100 more epochs take about as long as the first 100: 20 h per 100 epochs
hours=$(( (n_epochs - 100) / 5 )); (( hours < 6 )) && hours=6
mkdir -p logs
for name in "$@"; do
    config="configs/exp/$name.yml"
    [[ -f "$config" ]] || { echo "Missing $config (run name = config name)" >&2; exit 2; }
    if squeue -u "$USER" -h -o "%j" | grep -x -e "$name" -e "eval-$name" -e "ckpt-$name" -e "valbest-$name" >/dev/null; then
        echo "$name is already queued or running" >&2; exit 2
    fi
    train=$(sbatch --parsable --time="${TRAIN_TIME:-$hours:00:00}" --job-name="$name" \
        --export=ALL,CONFIG="$config",RESUME="$name",N_EPOCHS="$n_epochs" cluster/train.sbatch)
    evaluation=$(sbatch --parsable --dependency=afterok:"$train" --kill-on-invalid-dep=yes --time=2:00:00 \
        --job-name="eval-$name" --export=ALL,SUITES="mvsec_dt1 mvsec_dt4",RUNS="$name" cluster/eval.sbatch)
    echo "$name: continue to $n_epochs epochs $train, evaluation $evaluation"
    if grep -q "^checkpoints:" "$config"; then
        ckpt=$(sbatch --parsable --dependency=afterok:"$train",afterany:"$evaluation" --kill-on-invalid-dep=yes \
            --time=4:00:00 --job-name="ckpt-$name" \
            --export=ALL,SUITES="mvsec_dt1",RUNS="$name",CHECKPOINTS="epoch_000? epoch_0??9 val_*" cluster/eval.sbatch)
        best=$(sbatch --parsable --dependency=afterok:"$train",afterany:"$ckpt" --kill-on-invalid-dep=yes \
            --time=2:00:00 --job-name="valbest-$name" \
            --export=ALL,SUITES="mvsec_dt4",RUNS="$name",CHECKPOINTS="val_*" cluster/eval.sbatch)
        echo "$name: checkpoint evaluations $ckpt, $best"
    fi
done
