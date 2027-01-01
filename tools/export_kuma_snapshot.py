"""Export only numerical results, configs and job identifiers from the Kuma runs."""
import argparse
import csv
import math
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

FOLDERS = (
    "evflow-reset12-kuma-20261221", "evflow-voxel-aff1-to200",
    "evflow-pixelwise-20261222", "evflow-global-adaptive-20261222",
    "evflow-miconi-20261222", "evflow-lagged-spatial-20261223",
    "evflow-acc13-20261224", "evflow-depthgn-20261224",
    "evflow-split-20261225", "evflow-depthtv-20261225",
    "evflow-lateral-20261226", "evflow-lagpair-20261226", "evflow-tied-20261226",
    "evflow-angular-20261227", "evflow-pixel-oja-20261227",
    "evflow-diagonal-20261228", "evflow-conv-oja-20261229", "evflow-conv-pair-20261230",
    "evflow-motion5-20261231", "evflow-affine-relu-20270101", "evflow-affine-both-20270101",
    "evflow-hebb-pool-20270101",
)
SEQS = ["indoor_flying1", "indoor_flying2", "indoor_flying3", "outdoor_day1"]


def table(p):
    if not p.exists():
        return []
    with p.open() as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def collect(root, out):
    for subdir in ("metrics", "configs"):
        (out / subdir).mkdir(exist_ok=True, parents=True)
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    retry = root / FOLDERS[0] / "retry-cuda"
    jobs, evaluation, scores = [], [], []
    for group in FOLDERS:
        folder = root / group
        voxel = group == FOLDERS[1]
        runs = [next(folder.glob("s7*.yml")).stem] if voxel else sorted(
            d.name for d in (folder / "runs").iterdir() if d.is_dir() and d.name.startswith("s"))
        for name in runs:
            run = folder if voxel else folder / "runs" / name
            cfg = (folder if voxel else folder / ("configs" if group == FOLDERS[0]
                   else "code/configs/exp")) / (name + ".yml")
            shutil.copyfile(cfg, out / "configs" / cfg.name)
            if (retry / "fresh" / name).is_dir():
                run = retry / "fresh" / name
            job = dict(batch=group, run=name)
            for part in ("train", "eval"):
                job_id = retry / "ids" / (name+"."+part)
                if not job_id.is_file():
                    job_id = run / (part+".id")
                job[part+"_id"] = job_id.read_text().strip()
                assert job[part+"_id"].isdigit()
            jobs.append(job)
            for path in (folder / "metrics").glob(name+".*"):
                if path.suffix == ".csv":
                    (out / "metrics" / path.name).write_text(path.read_text())
            rows = table(out / "metrics" / (name+".csv"))
            if rows:
                epochs = [int(r["epoch"]) for r in rows]
                assert epochs == sorted(set(epochs)), name
                for r in rows:
                    assert all(math.isfinite(float(v)) for v in r.values() if v), name
            last = rows[-1] if rows else {}
            measured = [r for r in rows if r["aee_mvsec_dt1"]]
            recent = measured[-1] if measured else {}
            final = next((r for r in measured if int(r["epoch"]) == 199), {})
            checkpoint = "epoch_0199" if name.startswith(("s10_", "s11_", "s12_", "s13_", "s14_", "s15_", "s16_", "s17_", "s18_", "s19_", "s20_", "s21_")) else "min_train_loss"
            evalpath = retry/"voxel-results" if voxel else run/"results"
            suite = "MVSEC_dt1_ckpt-epoch_0199" if checkpoint == "epoch_0199" else "MVSEC_dt1"
            detailed = [dict(r,checkpoint=checkpoint) for r in table(evalpath/"runs.csv")
                        if r["suite"] in ("train",suite)]
            evaluation.extend(detailed)
            aee = {r["sequence"].replace("_data",""):float(r["value"]) for r in detailed
                   if r["suite"]==suite and r["metric"]=="AEE"}
            scores.append(dict(run=name, epochs_done=(int(last["epoch"])+1 if rows else 0),
                               last_train_loss=last.get("loss",""), last_od2_dt1=last.get("aee_od2_dt1",""),
                               latest_test_epoch=(int(recent["epoch"])+1 if recent else ""),
                               latest_mvsec_dt1=recent.get("aee_mvsec_dt1",""),
                               epoch200_mvsec_dt1=final.get("aee_mvsec_dt1",""),
                               eval_checkpoint=checkpoint, **{k:aee.get(k,"") for k in SEQS},
                               eval_mean=sum(aee[k] for k in SEQS)/4 if all(k in aee for k in SEQS) else ""))
    assert len(set(j["run"] for j in jobs)) == len(jobs) == 71
    ids = [j[p+"_id"] for j in jobs for p in ("train","eval")]
    assert len(set(ids)) == len(ids)
    lines = subprocess.check_output(["sacct","-nXP","-j",",".join(ids),"-o","JobIDRaw,State"],text=True)
    states = dict(x.split("|")[:2] for x in lines.splitlines() if "|" in x)
    for job in jobs:
        for part in ("train","eval"):
            job[part+"_state"] = states.get(job[part+"_id"],"unknown")
        job["as_of"] = timestamp
    # Only numeric results from completed IF1 evaluations.
    for stage, batch, n in (("s15", "evflow-lateral-20261226", 6),
                            ("s17", "evflow-tied-20261226", 2),
                            ("s18", "evflow-angular-20261227", 2)):
        folder = root / batch
        for epoch in (20, 50, 100, 150, 200):
            job_file = folder / f"gt-{epoch}.id"
            if not job_file.exists():
                continue
            job = job_file.read_text().strip()
            assert job.isdigit()
            log = folder / "logs" / f"gt-{epoch}-{job}.out"
            if not log.exists() or f"GT_OK {epoch}" not in log.read_text():
                continue
            for kind, count in (("summary", n*2), ("frames", n*20)):
                src = folder / f"gt-{job}" / f"DepthGN-GT-{kind}.csv"
                rows = table(src)
                assert len(rows) == count and all(int(r['epoch']) == epoch for r in rows)
                shutil.copyfile(src, out/"metrics"/f"gt-{stage}-ep{epoch:03d}-{kind}.csv")
    results = []
    for path in sorted((root/"evflow-minloss-20261230"/"results").glob("s*/score.csv")):
        row, = table(path)
        assert list(row) == ["run", "epoch", "loss", *SEQS, "mean", "job_id"]
        assert row["run"].startswith(path.parent.name+"_") and row["job_id"].isdigit()
        assert all(math.isfinite(float(row[k])) for k in ("loss", "mean", *SEQS))
        results.append(row)
    if results:
        save(out/"metrics"/"minloss-eval.csv", results)
    save(out/"jobs.csv", jobs)
    save(out/"scores.csv", scores)
    save(out/"evaluation.csv", evaluation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scratch", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    collect(args.scratch, args.out)
