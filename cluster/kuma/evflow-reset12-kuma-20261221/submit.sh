#!/bin/bash -l
set -eo pipefail
umask 077
cd ~/projects/event-flow-baselines
TOOLS=/scratch/$USER/evflow-kuma-tools
source "$TOOLS/env.sh"
set -u
R=/scratch/$USER/evflow-reset12-kuma-20261221
[[ $(hostname -s) = kuma* && $(git rev-parse HEAD) = 529a6fb2fbd9be088ab610803bdf61e5d786ed7c && $(wc -l < "$R/manifest.tsv") -eq 12 ]]
exec 9>"$R/submit.lock"
flock -n 9 || exit 1
unset CONFIG RESUME N_EPOCHS RUNS SUITES MODELS CHECKPOINTS REFERENCE STRIDE FLOW_DT_REF SBATCH_QOS SBATCH_PARTITION SBATCH_ACCOUNT MLFLOW_RUN_ID
export EVFLOW_METRICS_DIR="$R/metrics"
queue=$(squeue -h -u "$USER" -o '%j')
opts=(--parsable --output="$R/logs/%x-%j.out" --qos=academic -p l40s -A master -c 8 --mem=32G --gres=gpu:1)
while IFS=$'\t' read -r name runid done_epochs; do
    base="$R/runs/$name"
    export EVFLOW_MLRUNS="$base/mlruns" RESULTS_DIR="$base/results"
    export MLFLOW_TRACKING_URI="file://$EVFLOW_MLRUNS"
    if [[ -s "$base/train.id" ]]; then continue; fi
    if grep -Fxq -e "$name" -e "eval-$name" <<< "$queue"; then echo "Already queued $name"; continue; fi
    export CONFIG="$R/configs/$name.yml" N_EPOCHS=200
    unset RESUME
    if [[ $runid != '-' ]]; then export RESUME="$runid"; fi
    [[ -s "$CONFIG" ]]
    train=$(sbatch "${opts[@]}" --time=2-00:00:00 --job-name="$name" --export=ALL "$TOOLS/train.sbatch" 2>>"$R/submission.log") || { tail -6 "$R/submission.log"; exit 1; }
    train=${train%%;*}
    [[ "$train" =~ ^[0-9]+$ ]]
    echo "$train" > "$base/train.id"
    echo "TRAIN $train $name from $done_epochs"
done < "$R/manifest.tsv"
unset CONFIG RESUME N_EPOCHS
while IFS=$'\t' read -r name runid done_epochs; do
    base="$R/runs/$name"
    [[ -s "$base/train.id" && ! -s "$base/eval.id" ]] || continue
    train=$(cat "$base/train.id")
    export EVFLOW_MLRUNS="$base/mlruns" RESULTS_DIR="$base/results"
    export MLFLOW_TRACKING_URI="file://$EVFLOW_MLRUNS" RUNS="$name" SUITES=mvsec_dt1
    ev=$(sbatch "${opts[@]}" --dependency="afterok:$train" --kill-on-invalid-dep=yes --time=03:00:00 --job-name="eval-$name" --export=ALL "$TOOLS/eval.sbatch" 2>>"$R/submission.log") || { tail -6 "$R/submission.log"; exit 1; }
    ev=${ev%%;*}
    [[ "$ev" =~ ^[0-9]+$ ]]
    echo "$ev" > "$base/eval.id"
    echo "EVAL $ev after $train"
done < "$R/manifest.tsv"
