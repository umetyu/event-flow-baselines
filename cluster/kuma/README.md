# Kuma training history

[Jobs](../../report_data/kuma/jobs.csv) maps each run to the batch directory below. [Configs](../../report_data/kuma/configs/) contains the actual YAML used by the cluster. The common source revision before the Kuma changes was `529a6fb2fbd9be088ab610803bdf61e5d786ed7c`. Each archived source patch targets that starting point separately. The main branch integrates the variants together.

| Batch | Conditions | Code and provenance |
|---|---:|---|
| [Reset](evflow-reset12-kuma-20261221/) | 12 | See manifest.tsv for Izar epochs at migration. Entries with a dash started fresh. Job IDs in the table refer to successful retries. |
| [Voxel affine](evflow-kuma-tools/voxel.sh) | 1 | Resumed from epoch 100. |
| [Pixelwise](evflow-pixelwise-20261222/) | 3 | Local and spatiotemporal mixing, plus a two-channel variant. |
| [Global adaptive](evflow-global-adaptive-20261222/) | 1 | Scene-level adaptation. |
| [Miconi](evflow-miconi-20261222/) | 2 | Learned mixing and differentiable plasticity. |
| [Lagged spatial](evflow-lagged-spatial-20261223/) | 1 | Delayed spatial associations. |
| [Accumulated TS](evflow-acc13-20261224/) | 13 | S10, including one voxel control. |
| [Depth stabilization](evflow-depthgn-20261224/) | 2 | S11, initialized from scratch. |

The archived submit scripts refer to the original Slurm directories, locks and revision checks. They document the actual submissions. For a separate run, use a fresh output directory and the corresponding YAML. The same interpolation code and training loss are used across conditions. The model weights and raw sensor files remain on cluster storage.

## Reproducing a run

Run from the repository root with the training, OD2 and MVSEC data already staged. The environment script assumes the existing Kuma virtual environment. Choose a fresh directory in scratch for the run.

~~~bash
export EVFLOW_DATA="$HOME/evflow-data"
source cluster/kuma/evflow-kuma-tools/env.sh
name=s11_06_evflownet-ts80-ad1-gn0_w1000_seed0
run=$(mktemp -d "/scratch/$USER/flow-XXXXXX")
export EVFLOW_MLRUNS="$run/mlruns" EVFLOW_METRICS_DIR="$run/metrics"
export MLFLOW_TRACKING_URI="file://$EVFLOW_MLRUNS"
export CONFIG="$PWD/report_data/kuma/configs/$name.yml" N_EPOCHS=200
mkdir -p "$run/metrics" "$run/mlruns" "$run/results"
train=$(sbatch --parsable --account=master --qos=academic --job-name="$name" --output="$run/train-%j.out" cluster/kuma/evflow-depthgn-20261224/train.sbatch)
export RUNS="$name" SUITES=mvsec_dt1 CHECKPOINTS=epoch_0199 RESULTS_DIR="$run/results"
sbatch --account=master --qos=academic --dependency="afterok:${train%%;*}" --output="$run/eval-%j.out" cluster/kuma/evflow-depthgn-20261224/eval.sbatch
~~~

The two S11 runs use 8 samples per batch, seed 0, Adam at 0.0002, 1,000 events per input and 10,000 per loss. The final evaluation is linked to the successful training job. Only the 200th epoch uses checkpoint index 199. A successful GPU check exercises the real loss and a strict model reload at the evaluation resolution.

~~~bash
python test_interpolation.py cuda
python check_depth2.py
TRACE_DEVICE=cuda TRACE_REAL=1 PIXEL_TEST_DEVICE=cuda python -m unittest tests.test_hebbian tests.test_pixelwise tests.test_global_adaptive tests.test_trace_fusion tests.test_lagged_spatial
~~~

## Updating the results

From the workstation, run `KUMA_HOST=your_login@kuma1.hpc.epfl.ch bash tools/sync_kuma_results.sh` with the original scratch directories available. Review the changes under `report_data/kuma` before committing. The script reads Slurm records and updates the tables, CSV files and configs locally. It does not submit jobs or push changes.
