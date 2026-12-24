set -eo pipefail
export EVFLOW_DATA="$(cd ../pilot; pwd)" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=2
for suffix in dt base; do
 name=$1-$suffix
 dir="$EVFLOW_DATA/$name"
 mkdir -p "$dir"
 python -u train_flow.py --config "$EVFLOW_DATA/$name.yml" --path_mlflow "$dir/mlruns" --run_name "$name" > "$dir/log" 2>&1
done
