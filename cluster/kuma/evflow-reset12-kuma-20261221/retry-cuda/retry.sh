set -euo pipefail
umask 077
cd "$D/code"
exec 9>"$D/retry.lock"
flock -n 9
probe=$(cat "$D/probe.id")
[[ "$probe" = 5365826 ]]
state=$(sacct -nXP -j "$probe" -o State |head -1)
case "$state" in
PENDING|RUNNING|COMPLETING) dep=("--dependency=afterok:$probe");;
COMPLETED) grep -q 'PASS cuda' "$D/probe-$probe.out"; dep=();;
*) echo "probe state: $state"; exit 1;;
esac
[[ $(wc -l < "$R/manifest.tsv") -eq 12 ]]
test -s "$D/interpolation.patch"
mkdir -p "$D/ids" "$D/logs"
unset CONFIG RESUME N_EPOCHS RUNS SUITES MODELS CHECKPOINTS REFERENCE STRIDE FLOW_DT_REF MLFLOW_RUN_ID
export EVFLOW_DATA="$HOME/evflow-data" EVFLOW_METRICS_DIR="$R/metrics"
for job in train eval; do
    awk '/^nvidia-smi$/ {print "export CUDA_MODULE_LOADING=EAGER"; print "export CUDA_CACHE_PATH=\"${TMPDIR:-/tmp}/evflow-$SLURM_JOB_ID/cache\""; print "export PYTORCH_KERNEL_CACHE_PATH=\"${TMPDIR:-/tmp}/evflow-$SLURM_JOB_ID/torch\""; print "mkdir -p \"$CUDA_CACHE_PATH\" \"$PYTORCH_KERNEL_CACHE_PATH\""}{print}' "$T/$job.sbatch" > "$D/$job.sbatch"
    sed -i '/^nvidia-smi$/a "$BENCHMARK_PYTHON" -B -u test_interpolation.py cuda' "$D/$job.sbatch"
    bash -n "$D/$job.sbatch"
done
opts=(--parsable --output="$D/logs/%x-%j.out" --qos=academic -p l40s -A master -c 8 --mem=32G --gres=gpu:1 --exclude=kl001,kl013 --kill-on-invalid-dep=yes --export=ALL)
queue=$(squeue -u "$USER" -h -o '%j')
function submit_once() {
 local file="$D/ids/$1" tag="$2" id
 shift 2
 if test -s "$file"; then return 0; fi
 if grep -Fxq "$tag" <<< "$queue"; then echo "duplicate $tag"; exit 1; fi
 id=$(sbatch "${opts[@]}" --job-name="$tag" "$@" 2>>"$D/sbatch.log") || { tail -6 "$D/sbatch.log"; exit 1; }
 id=${id%%;*}
 [[ $id =~ ^[0-9]+$ ]]
 echo "$id" > "$file"
 echo "$id $tag"
}
function set_store() {
 local dir="$R/runs/$1"
 if [[ $2 == '-' ]]; then dir="$D/fresh/$1"; mkdir -p "$dir/results"; fi
 export EVFLOW_MLRUNS="$dir/mlruns" RESULTS_DIR="$dir/results"
 export MLFLOW_TRACKING_URI="file://$EVFLOW_MLRUNS"
}
while IFS=$'\t' read -r name rid done_epochs; do
    set_store "$name" "$rid"
    export CONFIG="$R/configs/$name.yml" N_EPOCHS=200
    test -f "$CONFIG"
    unset RESUME
    if [[ "$rid" != '-' ]]; then
       export RESUME="$rid"
       [[ $(wc -l < "$R/metrics/$name.csv") -eq $((done_epochs+1)) ]]
       test -s "$EVFLOW_MLRUNS"/*/"$rid"/artifacts/checkpoints/last_state.pth
    fi
    submit_once "$name.train" "$name" "${dep[@]}" --time=2-00:00:00 "$D/train.sbatch"
done < "$R/manifest.tsv"
unset CONFIG RESUME N_EPOCHS
export SUITES=mvsec_dt1
export RUNS=s7_evflownet-voxel5-aff1_w1000_seed0
export EVFLOW_MLRUNS="$V/mlruns" MLFLOW_TRACKING_URI="file://$V/mlruns" RESULTS_DIR="$D/voxel-results"
mkdir -p "$RESULTS_DIR"
submit_once "$RUNS.eval" "eval-$RUNS" "${dep[@]}" --time=03:00:00 "$D/eval.sbatch"
while IFS=$'\t' read -r name rid done_epochs; do
    set_store "$name" "$rid"
    export RUNS="$name"
    train=$(cat "$D/ids/$name.train")
    submit_once "$name.eval" "eval-$name" "--dependency=afterok:$train" --time=03:00:00 "$D/eval.sbatch"
done < "$R/manifest.tsv"
