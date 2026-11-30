#!/bin/bash
# Step 6, the 3 x 3 table (meeting of 2026-11-27), from the repository root:
#   bash cluster/submit_step6.sh            # 9 trainings + the Gallego optimization
#   bash cluster/submit_step6.sh --all      # also the ConvGRU count image trained here (low priority)
# Trainings go through cluster/submit_step5.sh (validation on MVSEC chunks and outdoor_day2, checkpoints,
# 20 h limit, evaluations chained). Runs whose loss still decreases at epoch 100 can be continued with
#   bash cluster/submit_extend.sh 200 <run name>
set -eo pipefail
configs=(
    configs/exp/s6_evflownet-tsn_w1000_seed0.yml
    configs/exp/s6_evflownet-tsw5_w1000_seed0.yml
    configs/exp/s6_evflownet-tsw20_w1000_seed0.yml
    configs/exp/s6_evflownet-tsw80_w1000_seed0.yml
    configs/exp/s6_gru-evflownet-voxel5_w1000_seed0.yml
    configs/exp/s6_gru-evflownet-tsn_w1000_seed0.yml
    configs/exp/s6_gru-evflownet-tsw5_w1000_seed0.yml
    configs/exp/s6_gru-evflownet-tsw20_w1000_seed0.yml
    configs/exp/s6_gru-evflownet-tsw80_w1000_seed0.yml
)
if [[ "${1:-}" == "--all" ]]; then
    configs+=(configs/exp/s6_gru-evflownet-cnt_w1000_seed0.yml)
fi
bash cluster/submit_step5.sh "${configs[@]}"

# Optimization row: Gallego et al. 2018 (one flow vector per 32 px patch), every 50th ground-truth map as the
# earlier optimization runs; the networks are also scored on the same maps (suite MVSEC_dt1_stride50)
source cluster/env.sh
if ! squeue -u "$USER" -h -o "%j" | grep -x "opt-gallego" >/dev/null; then
    job=$(sbatch --parsable --job-name=opt-gallego \
        --export=ALL,PRESET=gallego,SUITES="mvsec_dt1",STRIDE=50 cluster/optim.sbatch)
    echo "opt-gallego_n30000: optimization $job"
fi
