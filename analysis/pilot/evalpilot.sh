set -eo pipefail
export EVFLOW_DATA="$(cd ../pilot; pwd)" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=2
for suffix in dt base; do
 dir="$EVFLOW_DATA/$1-$suffix"
 id=$(awk '/MLflow run ID/{print $4}' "$dir/log")
 python -u eval_flow.py "$id" --path_mlflow "$dir/mlruns" --path_results "$dir/results/" --config configs/exp/eval_mvsec_dt1.yml >"$dir/eval.log" 2>&1
done
