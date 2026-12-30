#!/bin/bash -l
set -eo pipefail
umask 077
cd "/scratch/$USER/evflow-minloss-20261230"
mkdir -p logs results
exec 9>submit.lock
flock -n 9
source /scratch/$USER/evflow-kuma-tools/env.sh
"$BENCHMARK_PYTHON" -B score.py check
[[ ${1:-} != check ]] || exit 0
opts=(--parsable --qos=academic -A master -p l40s --gres=gpu:1 --exclude=kl001,kl013 -c 8 --mem=32G --time=01:00:00 --kill-on-invalid-dep=yes --output="$PWD/logs/%x-%A_%a.out")
function submit_minimum_eval(){
    local file=$1 tag=$2 id
    shift 2
    [[ ! -s "$file" ]] || return 0
    if squeue -hu "$USER" -o '%j' | grep -Fx "$tag"; then exit 1; fi
    id=$(sbatch "${opts[@]}" --job-name="$tag" "$@")
    id=${id%%;*}
    [[ "$id" =~ ^[0-9]+$ ]]
    echo "$id" > "$file"
    echo "$id $tag"
}
[[ $(wc -l <runs.tsv) == 35 ]]
submit_minimum_eval batch.id minloss-dt1 --array=0-33%4 eval.sbatch
read -r tag batch name train_id < <(tail -1 runs.tsv)
[[ "$tag" == s21_01 ]]
dep=()
case $(sacct -nXP -j "$train_id" -o State |head -1) in
    COMPLETED) ;;
    RUNNING|PENDING|COMPLETING) dep=("--dependency=afterok:$train_id");;
    *) echo "Inspect S21 training"; exit 1;;
esac
submit_minimum_eval s21.id minloss-s21 "${dep[@]}" eval.sbatch 34
