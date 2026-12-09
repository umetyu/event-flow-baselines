#!/bin/bash
# Validation AEE on the outdoor_day2 segment (suite od2_dt1, data in $EVFLOW_DATA/OD2/, see tools/trim_h5.py):
# one job for the final weights of all runs, and one job per run for its saved epoch checkpoints.
#   bash cluster/submit_od2.sh                       # default runs below
#   bash cluster/submit_od2.sh 's7_*' s6_evflownet-tsm-vel_w1000_seed0
set -eo pipefail
cd "$(dirname "$0")/.."
source cluster/env.sh
set -u
mkdir -p logs

ls "$EVFLOW_DATA"/OD2/*.h5 >/dev/null 2>&1 || { echo "no $EVFLOW_DATA/OD2/*.h5: cut the segment with tools/trim_h5.py first"; exit 1; }

if [[ $# -gt 0 ]]; then
    patterns=("$@")
else
    patterns=("s5b_evflownet-voxel5_*" "s5b_evflownet-cnt_*" "s6_evflownet-*" "s6_gru-evflownet-*-lr5e-05_*" "s7_*")
fi

# expand the patterns to run names that exist in mlruns/
mapfile -t names < <("$BENCHMARK_PYTHON" - "$EVFLOW_MLRUNS" "${patterns[@]}" <<'PY'
import fnmatch, glob, os, sys
mlruns, patterns = sys.argv[1], sys.argv[2:]
names = set()
for tag in glob.glob(os.path.join(mlruns, "*", "*", "tags", "mlflow.runName")):
    if "/.trash/" in tag:
        continue
    name = open(tag).read().strip()
    if any(fnmatch.fnmatch(name, p) for p in patterns):
        names.add(name)
print("\n".join(sorted(names)))
PY
)
[[ ${#names[@]} -gt 0 ]] || { echo "no runs match: ${patterns[*]}"; exit 1; }
echo "${#names[@]} runs: ${names[*]}"

job=$(sbatch --parsable --time=4:00:00 --job-name="od2-final" \
    --export=ALL,SUITES="od2_dt1",RUNS="${names[*]}" cluster/eval.sbatch)
echo "final weights: job $job"
for name in "${names[@]}"; do
    job=$(sbatch --parsable --time=2:00:00 --job-name="od2-ckpt-$name" \
        --export=ALL,SUITES="od2_dt1",RUNS="$name",CHECKPOINTS="epoch_*" cluster/eval.sbatch)
    echo "$name checkpoints: job $job"
done
