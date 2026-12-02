#!/bin/bash
# Store input, predicted and ground-truth flow of 20 ground-truth frames of indoor_flying1 (dt=1) for a few
# runs and plot them afterwards. From the repository root:
#   bash cluster/submit_dump.sh [run names]          # default: the four EV-FlowNet inputs
#   python experiments/plot_dump.py                   # after the job, on the login node
set -eo pipefail
source cluster/env.sh
set -u
runs="${*:-s5b_evflownet-voxel5_w1000_seed0 s5b_evflownet-cnt_w1000_seed0 s6_evflownet-tsn_w1000_seed0 s6_evflownet-tsw20_w1000_seed0}"
mkdir -p logs
job=$(sbatch --parsable --job-name=dump --time="${DUMP_TIME:-1:00:00}" \
    --export=ALL,SUITES="mvsec_dt1",RUNS="$runs",RESULTS_DIR="$PWD/results_dump",EVFLOW_DUMP="$PWD/results_dump/frames",EVFLOW_DUMP_SEQ="${DUMP_SEQ:-indoor_flying1}",EVFLOW_DUMP_FRAMES="${DUMP_FRAMES:-600:700:5}" \
    cluster/eval.sbatch)
echo "frame dump: job $job ($runs)"
