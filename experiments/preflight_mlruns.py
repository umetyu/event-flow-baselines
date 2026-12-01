"""
Checks (and repairs) the MLflow folder before training jobs are submitted, so that a job does not fail
minutes after it started (cluster/submit_step5.sh runs this first):

1. mlruns/.trash is MLflow's own folder for deleted experiments. A run folder moved there makes every
   experiment search fail (Experiment.__init__() missing 'name'). Such entries are moved out of mlruns,
   to the archive folder.
2. Earlier runs with the names about to be trained (e.g. a failed attempt) are moved to the archive folder,
   so that the results of the new run are not mixed with them. Nothing is deleted.
3. MLflow must be able to list the experiments.

    python experiments/preflight_mlruns.py --replace s5b_evflownet-cnt_w1000_seed0 ...
    python experiments/preflight_mlruns.py --archive_only RUN_NAME   # put a run aside by hand
"""

import argparse
import glob
import os
import shutil
import sys
import time


def is_experiment(folder):
    meta = os.path.join(folder, "meta.yaml")
    if not os.path.isfile(meta):
        return False
    text = open(meta).read()
    return "artifact_location:" in text and "\nname:" in "\n" + text and "experiment_id:" in text


def move(src, archive, why):
    os.makedirs(archive, exist_ok=True)
    dst = os.path.join(archive, os.path.basename(src))
    if os.path.exists(dst):
        dst += "_" + time.strftime("%Y%m%d-%H%M%S")
    shutil.move(src, dst)
    print("moved {} -> {} ({})".format(src, dst, why))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mlruns", default=os.environ.get("EVFLOW_MLRUNS", "mlruns"))
    parser.add_argument("--archive", default=os.path.join(os.path.expanduser("~"), "mlruns_archive"),
                        help="folder outside mlruns for runs put aside")
    parser.add_argument("--replace", nargs="*", default=[], help="run names about to be trained")
    parser.add_argument("--archive_only", nargs="*", default=[], help="run names to put aside, nothing else")
    args = parser.parse_args()
    mlruns = os.path.abspath(args.mlruns)
    archive = os.path.abspath(args.archive)
    if archive == mlruns or archive.startswith(mlruns + os.sep):
        sys.exit("The archive folder must be outside " + mlruns)

    names = set(args.replace) | set(args.archive_only)
    for tag in sorted(glob.glob(os.path.join(mlruns, "*", "*", "tags", "mlflow.runName"))):
        run_dir = os.path.dirname(os.path.dirname(tag))
        if os.path.basename(os.path.dirname(run_dir)) in (".trash", "models"):
            continue
        name = open(tag).read().strip()
        if name in names:
            move(run_dir, archive, "earlier run named " + name)
    if args.archive_only:
        return

    trash = os.path.join(mlruns, ".trash")
    if os.path.isdir(trash):
        for entry in sorted(os.listdir(trash)):
            path = os.path.join(trash, entry)
            if os.path.isdir(path) and not is_experiment(path):
                move(path, archive, "not an experiment, breaks MLflow inside .trash")
    # MLflow lists .trash whenever a running job looks up its run (e.g. to save weights): never remove it
    os.makedirs(trash, exist_ok=True)
    for entry in sorted(os.listdir(mlruns)):
        path = os.path.join(mlruns, entry)
        if os.path.isdir(path) and entry not in (".trash", "models") and not is_experiment(path):
            print("WARNING: {} does not look like an MLflow experiment folder (meta.yaml)".format(path))

    import mlflow
    from mlflow.entities import ViewType

    mlflow.set_tracking_uri("file:" + mlruns)
    try:
        experiments = mlflow.search_experiments(view_type=ViewType.ALL)
    except Exception as err:  # noqa: BLE001
        sys.exit("MLflow cannot read {}: {}".format(mlruns, err))
    print("mlruns OK: {} experiments in {}".format(len(experiments), mlruns))


if __name__ == "__main__":
    main()
