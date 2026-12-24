#!/usr/bin/env bash
# Kuma: bash /scratch/$USER/evflow-kuma-tools/voxel.sh --submit
# Continue the original seed-0, five-bin affine K=1 run on scratch. Preserve the original run.
set -eo pipefail
case "$(hostname -s)" in kuma*) ;; *) echo "Run on Kuma"; exit 1;; esac
tools="/scratch/$USER/evflow-kuma-tools"
cd "$HOME/projects/event-flow-baselines"
source "$tools/env.sh"
case "${1:---check}" in --check|--submit) mode=${1:---check} ;; *) echo "Use --check or --submit"; exit 2;; esac
test -d "$EVFLOW_DATA/training" && test -d "$EVFLOW_DATA/MVSEC" && test -s "$EVFLOW_DATA/MVSEC_od2/outdoor_day2_data.h5" || exit 1
exec 9>"$tools/launch.lock"
flock -n 9 || exit 1
unset SBATCH_QOS SBATCH_PARTITION SBATCH_ACCOUNT
set -u
umask 077

name=s7_evflownet-voxel5-aff1_w1000_seed0
run_id=c4a0df4dad8643748bfbe01aebf0a448
root="/scratch/$USER/evflow-voxel-aff1-to200"
if [[ "$mode" == --check ]]; then
    temp=$(mktemp -d "$tools/verify.XXXXXXXX")
    trap 'if [[ "$temp" == "$tools"/verify.???????? ]]; then rm -rf -- "$temp"; fi' EXIT
    root="$temp/preflight"
fi
export EVFLOW_MLRUNS="$root/mlruns" EVFLOW_METRICS_DIR="$root/metrics"
export MLFLOW_TRACKING_URI="file://$EVFLOW_MLRUNS" RESULTS_DIR="$root/results"
unset CONFIG RESUME N_EPOCHS RUNS SUITES MODELS CHECKPOINTS REFERENCE STRIDE FLOW_DT_REF

if [[ -s "$root/train.id" ]]; then
    echo "Already submitted: TRAIN $(cat "$root/train.id")"
    if [[ -s "$root/eval.id" ]]; then
        echo "EVAL $(cat "$root/eval.id")"
        exit 0
    fi
    echo "Missing evaluation ID. Check squeue before submitting any further jobs." >&2
    exit 1
fi
queue=$(squeue -h -u "$USER" -o '%j')
if grep -Fxq -e "$name" -e "eval-$name" <<< "$queue"; then
    echo "$name is already queued or running."
    exit 0
fi
if [[ -e "$root" ]]; then
    echo "Inspect existing scratch directory before retrying: $root" >&2
    exit 1
fi

"$BENCHMARK_PYTHON" - "$name" "$run_id" "$root" <<'PY'
import pickletools
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import yaml

from experiments.common import read_metric
from tools.export_report_data import export_metrics

name, run_id, work = sys.argv[1:]
root = Path(work)
sources = list(Path("mlruns").glob("[0-9]*/" + run_id))
if len(sources) != 1 or (sources[0] / "tags/mlflow.runName").read_text().strip() != name:
    sys.exit(f"Expected the original {name} in mlruns, run {run_id}")
source = sources[0]
loss = read_metric(str(source), "loss")
if [i for i, _ in loss] != list(range(100)):
    sys.exit("Expected the original 100 epochs (indices 0 to 99).")

config = yaml.safe_load(Path(f"configs/exp/{name}.yml").read_text())
model = config["model"]
expected = dict(name="EVFlowNet", encoding="voxel", num_bins=5, flow_head="affine", affine_k=1)
if (
    any(model.get(k) != v for k, v in expected.items())
    or model.get("flow_dt_ref")
    or model.get("input_dt_ref")
    or config["loader"]["seed"] != 0
    or config["data"]["window"] != 1000
):
    sys.exit("Expected the seed-0 voxel displacement baseline with affine K=1.")
config["loader"]["n_epochs"] = 200
config["epoch_aee"] = {
    "aee_od2_dt1": "configs/exp/eval_od2_dt1.yml",
    "aee_mvsec_dt1": "configs/exp/eval_mvsec_dt1.yml",
}
config["epoch_aee_steps"] = {"aee_mvsec_dt1": [149, 199]}

# train_flow.py prefers full state, then an epoch checkpoint, then the best weights.
art = source / "artifacts"
best = art / "model/data/model.pth"
state = art / "checkpoints/last_state.pth"
last = art / "checkpoints/epoch_0099.pth"
resume = state if state.is_file() else last if last.is_file() else best
if resume == best and loss[-1][1] >= min(value for _, value in loss[:-1]):
    sys.exit("No epoch-100 checkpoint and the best model is from another epoch.")

# Stage only the selected run. MLflow stores absolute file URIs at both levels.
with tempfile.TemporaryDirectory(dir=root.parent, prefix=".voxel-aff1-") as folder:
    stage = Path(folder)
    for sub in ("metrics", "logs", "results"):
        (stage / sub).mkdir()
    dest = stage / source
    dest.mkdir(parents=True)
    for sub in ("tags", "params", "metrics"):
        shutil.copytree(source / sub, dest / sub)
    for old, new, key, target in (
        (source.parent, dest.parent, "artifact_location", root / source.parent),
        (source, dest, "artifact_uri", root / source / "artifacts"),
    ):
        meta = yaml.safe_load((old / "meta.yaml").read_text())
        meta[key] = target.as_uri()
        (new / "meta.yaml").write_text(yaml.safe_dump(meta))
    for checkpoint in {best, resume}:
        copy = dest / checkpoint.relative_to(source)
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(checkpoint, copy)
        with zipfile.ZipFile(copy) as archive:
            if archive.testzip() is not None:
                sys.exit(f"Corrupt checkpoint: {checkpoint}")
            if checkpoint == state:
                # Inspect only the epoch field, without deserializing tensors on the login node.
                data = next(k for k in archive.namelist() if k.endswith("/data.pkl"))
                ops = pickletools.genops(archive.read(data))
                next(pos for op, value, pos in ops if value == "epoch")
                epoch = next(value for op, value, _ in ops if op.name.startswith("BININT"))
                if epoch != 99:
                    sys.exit(f"Unexpected full-state epoch index: {epoch}")
    if export_metrics(str(dest), name, str(stage / "metrics")) != 100:
        sys.exit("Failed to preserve the 100 original epochs.")
    (stage / (name + ".yml")).write_text(yaml.safe_dump(config, sort_keys=False))
    stage.rename(root)

print("Resume after 100 epochs:", resume.name, "(full state)" if resume == state else "(fresh optimizer)")
PY

echo "Scratch: $root"
options=(--parsable --output="$root/logs/%x-%j.out")
if [[ "$mode" == --check ]]; then
    wc -l "$root/metrics/$name.csv"
    sbatch --test-only --output="$root/logs/%x-%j.out" --time=24:00:00 --job-name="$name" "$tools/train.sbatch"
    sbatch --test-only --output="$root/logs/%x-%j.out" --time=02:00:00 --job-name="eval-$name" "$tools/eval.sbatch"
    echo "Checks passed. No jobs submitted."
    exit 0
fi
train=$(sbatch "${options[@]}" --time=24:00:00 --job-name="$name" \
    --export=ALL,CONFIG="$root/$name.yml",RESUME="$run_id",N_EPOCHS=200 "$tools/train.sbatch")
train=${train%%;*}
echo "$train" > "$root/train.id"
echo "TRAIN $train"
evaluation=$(sbatch "${options[@]}" --time=02:00:00 --job-name="eval-$name" \
    --dependency=afterok:"$train" --kill-on-invalid-dep=yes \
    --export=ALL,SUITES=mvsec_dt1,RUNS="$name" "$tools/eval.sbatch")
evaluation=${evaluation%%;*}
echo "$evaluation" > "$root/eval.id"
echo "EVAL $evaluation"
squeue -j "$train,$evaluation" -o "%.10i %.50j %.10T %R"

