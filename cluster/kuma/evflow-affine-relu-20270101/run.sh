#!/bin/bash -l
# One GPU smoke test, then two independent training and evaluation chains.
set -eo pipefail
umask 077
P=/scratch/$USER/evflow-affine-relu-20270101
cd "$P/code"
export EVFLOW_DATA="$HOME/evflow-data"
source /scratch/$USER/evflow-kuma-tools/env.sh
exec 9>"$P/submit.lock"
flock -n 9
sha256sum -c "$P/checked.sha256" --quiet
git diff --exit-code HEAD -- utils/iwe.py eval_flow.py loss/flow.py
cmp utils/iwe.py iwe_original.py
unset EVFLOW_CHECKPOINT EVFLOW_DUMP CONFIG RESUME N_EPOCHS RUNS SUITES MODELS CHECKPOINTS REFERENCE STRIDE FLOW_DT_REF MLFLOW_RUN_ID
export EVFLOW_METRICS_DIR="$P/metrics"
mapfile -t names < affine_retry.txt
[[ ${#names[@]} -eq 2 && $(sort -u affine_retry.txt | wc -l) -eq 2 ]]
for name in "${names[@]}"; do [[ "$name" == s24_* && -s "configs/exp/$name.yml" ]]; done
opts=(--parsable --qos=academic -A master --gres=gpu:1 --exclude=kl001,kl013 --kill-on-invalid-dep=yes --export=ALL --output="$P/logs/%x-%j.out")
function submit_affine_retry() {
    local file=$1 tag=$2 id
    shift 2
    [[ ! -s "$file" ]] || return 0
    if squeue -hu "$USER" -o '%j' | grep -Fx "$tag"; then exit 1; fi
    id=$(sbatch "${opts[@]}" --job-name="$tag" "$@" 2>>"$P/submit.log")
    id=${id%%;*}
    [[ "$id" =~ ^[0-9]+$ ]]
    echo "$id" > "$file"
    echo "$id $tag"
}
submit_affine_retry "$P/test.id" check-s24 -p mig24gb,l40s -c 4 --mem=22G --time=00:30:00 "$P/test.sh"
if [[ "${1:-}" = check ]]; then exit 0; fi
test_id=$(cat "$P/test.id")
deps=()
case $(sacct -nXP -j "$test_id" -o State | head -1) in
    COMPLETED) grep -qx S24_OK "$P/logs/check-s24-$test_id.out";;
    RUNNING|PENDING|COMPLETING) deps=("--dependency=afterok:$test_id");;
    *) echo "Inspect GPU test $test_id";exit 1;;
esac
opts+=(-p l40s -c 8 --mem=32G)
for name in "${names[@]}"; do
    base="$P/runs/$name"
    unset RUNS SUITES
    mkdir -p "$base/results"
    export EVFLOW_MLRUNS="$base/mlruns" RESULTS_DIR="$base/results"
    export MLFLOW_TRACKING_URI="file://$EVFLOW_MLRUNS"
    export CONFIG="$P/code/configs/exp/$name.yml" N_EPOCHS=200
    submit_affine_retry "$base/train.id" "$name" "${deps[@]}" --time=2-00:00:00 "$P/train.sbatch"
    unset CONFIG N_EPOCHS
    export RUNS="$name" SUITES=mvsec_dt1
    submit_affine_retry "$base/eval.id" "eval-$name" --dependency="afterok:$(cat "$base/train.id")" --time=03:00:00 "$P/eval.sbatch"
done
