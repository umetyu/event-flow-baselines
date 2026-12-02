#!/bin/bash
# Evaluate the time-surface runs again after the fix of eval_flow.py (before, the evaluation fed them a
# voxel grid). From the repository root:
#   bash cluster/reeval_ts.sh
# Their earlier evaluation results (results_inference/<run id>, results_diag, results_dump) are deleted;
# runs whose evaluation jobs are still queued are left alone (those jobs use the fixed code). For the
# others, the evaluation chain of cluster/submit_step5.sh is submitted again.
set -eo pipefail
source cluster/env.sh
set -u
queued=$(squeue -u "$USER" -h -o "%j")
mapfile -t runs < <("$BENCHMARK_PYTHON" - "$EVFLOW_MLRUNS" <<'PY'
import glob, os, sys
for tag in sorted(glob.glob(os.path.join(sys.argv[1], "*", "*", "tags", "mlflow.runName"))):
    run = os.path.dirname(os.path.dirname(tag))
    model = os.path.join(run, "params", "model")
    if os.path.isfile(model) and "'encoding': 'ts'" in open(model).read():
        weights = os.path.join(run, "artifacts", "model", "data", "model.pth")
        print("{} {} {}".format(open(tag).read().strip(), os.path.basename(run), int(os.path.isfile(weights))))
PY
)
rm -rf results_diag results_dump
mkdir -p logs
for line in "${runs[@]}"; do
    read -r name run_id has_weights <<< "$line"
    rm -rf "results_inference/$run_id"
    # only a queued training or main evaluation covers dt1/dt4 of the final weights
    if grep -x -e "$name" -e "eval-$name" <<< "$queued" >/dev/null; then
        echo "$name: training or evaluation queued, it evaluates with the fixed code"
        continue
    fi
    if grep -x -e "ckpt-$name" -e "valbest-$name" <<< "$queued" >/dev/null; then
        evaluation=$(sbatch --parsable --time=2:00:00 --job-name="eval-$name" \
            --export=ALL,SUITES="mvsec_dt1 mvsec_dt4",RUNS="$name" cluster/eval.sbatch)
        echo "$name: evaluation $evaluation (checkpoint jobs already queued)"
        continue
    fi
    [[ "$has_weights" == 1 ]] || { echo "$name: no weights, skipped"; continue; }
    evaluation=$(sbatch --parsable --time=2:00:00 --job-name="eval-$name" \
        --export=ALL,SUITES="mvsec_dt1 mvsec_dt4",RUNS="$name" cluster/eval.sbatch)
    msg="$name: evaluation $evaluation"
    if compgen -G "mlruns/*/$run_id/artifacts/checkpoints/*.pth" >/dev/null; then
        ckpt=$(sbatch --parsable --dependency=afterany:"$evaluation" --time=4:00:00 --job-name="ckpt-$name" \
            --export=ALL,SUITES="mvsec_dt1",RUNS="$name",CHECKPOINTS="epoch_000? epoch_0??9 val_*" cluster/eval.sbatch)
        best=$(sbatch --parsable --dependency=afterany:"$ckpt" --time=2:00:00 --job-name="valbest-$name" \
            --export=ALL,SUITES="mvsec_dt4",RUNS="$name",CHECKPOINTS="val_*" cluster/eval.sbatch)
        msg="$msg, checkpoints $ckpt, $best"
    fi
    echo "$msg"
done
