#!/bin/bash
# Magnitude / direction diagnostics on MVSEC dt=1 (prediction vs ground-truth magnitude, best scale, angle),
# kept apart from the main tables in results_diag/. From the repository root:
#   bash cluster/submit_diag.sh [run names]     # default: the four EV-FlowNet inputs
# then: python experiments/diagnose.py --csv results_diag/runs.csv
set -eo pipefail
source cluster/env.sh
set -u
runs="${*:-s5b_evflownet-voxel5_w1000_seed0 s5b_evflownet-cnt_w1000_seed0 s6_evflownet-tsn_w1000_seed0 s6_evflownet-tsw20_w1000_seed0}"
mkdir -p logs
job=$(sbatch --parsable --job-name=diag --time="${DIAG_TIME:-1:30:00}" \
    --export=ALL,SUITES="mvsec_dt1",RUNS="$runs",RESULTS_DIR="$PWD/results_diag" cluster/eval.sbatch)
echo "diagnostics: job $job ($runs)"
