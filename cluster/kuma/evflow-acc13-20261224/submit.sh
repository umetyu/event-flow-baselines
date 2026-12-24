#!/bin/bash -l
set -eo pipefail
umask 077
P=/scratch/$USER/evflow-acc13-20261224
T=/scratch/$USER/evflow-kuma-tools
cd "$P/code"
export EVFLOW_DATA="$HOME/evflow-data"
source "$T/env.sh"
set -u
exec 9>"$P/submit.lock"
flock -n 9
test "$(git rev-parse HEAD)" = 529a6fb2fbd9be088ab610803bdf61e5d786ed7c
git diff --exit-code HEAD -- utils/iwe.py eval_flow.py loss/
cmp utils/iwe.py iwe_original.py
unset CONFIG RESUME N_EPOCHS RUNS SUITES MODELS CHECKPOINTS REFERENCE STRIDE FLOW_DT_REF MLFLOW_RUN_ID
export EVFLOW_METRICS_DIR="$P/metrics"
j=$(cat "$P/test.id")
case $(sacct -nXP -j "$j" -o State |head -1) in
    COMPLETED) grep -q '^ACC13_OK$' "$P/logs/check-$j.out"; dep=();;
    PENDING|RUNNING|COMPLETING) echo "GPU check $j still running"; exit 2;;
    *) echo "GPU check $j failed or unavailable"; exit 1;;
esac
opts=(--parsable --qos=academic -p l40s -A master -c 8 --mem=32G --gres=gpu:1 --exclude=kl001,kl013 --kill-on-invalid-dep=yes --export=ALL --output="$P/logs/%x-%j.out")
queue=$(squeue -hu "$USER" -o '%j')
function submit_trace_job() {
    local file="$1" tag="$2" id
    shift 2
    test ! -s "$file" || return 0
    if grep -Fxq "$tag" <<< "$queue"; then echo "Duplicate job $tag";exit 1;fi
    id=$(sbatch "${opts[@]}" --job-name="$tag" "$@" 2>>"$P/submit.log") || { tail -8 "$P/submit.log"; exit 1; }
    id=${id%%;*}
    [[ "$id" =~ ^[0-9]+$ ]]
    echo "$id" > "$file"
    echo "$id $tag"
}
mapfile -t names <acc13.txt
test "${#names[@]}" = 13
sha256sum -c "$P/checked.sha256" > "$P/integrity.log"
for idx in 9 10 11 12 13 7 8 3 4 1 2 5 6; do
    name=${names[$((idx-1))]}
    base="$P/runs/$name"
    mkdir -p "$base/results"
    export EVFLOW_MLRUNS="$base/mlruns" RESULTS_DIR="$base/results"
    export MLFLOW_TRACKING_URI="file://$EVFLOW_MLRUNS"
    export CONFIG="$P/code/configs/exp/$name.yml" N_EPOCHS=200
    test -s "$CONFIG"
    unset RUNS SUITES CHECKPOINTS
    submit_trace_job "$base/train.id" "$name" "${dep[@]}" --time=2-00:00:00 "$P/train.sbatch"
    tr_id=$(cat "$base/train.id")
    unset CONFIG N_EPOCHS
    export RUNS="$name" SUITES=mvsec_dt1 CHECKPOINTS=epoch_0199
    submit_trace_job "$base/eval.id" "eval-$name" --dependency="afterok:$tr_id" --time=03:00:00 "$P/eval.sbatch"
done
