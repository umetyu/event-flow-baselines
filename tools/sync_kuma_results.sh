#!/usr/bin/env bash
# Run on the workstation. Only downloads experiment records, never submits or pushes.
set -euo pipefail
cd "$(dirname "$0")/.."
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=12 \
    -i "$HOME/.ssh/id_ed25519" "${KUMA_HOST:-$USER@kuma1.hpc.epfl.ch}" '
    set -eo pipefail
    root="/scratch/$USER"
    source "$root/evflow-kuma-tools/env.sh" >&2
    tmp=$(mktemp -d)
    trap "rm -rf -- \"$tmp\"" EXIT
    "$BENCHMARK_PYTHON" -B - "$root" "$tmp"
    tar czf - -C "$tmp" jobs.csv scores.csv evaluation.csv metrics configs
' < tools/export_kuma_snapshot.py > "$temp/results.tar.gz"
python3 - "$temp" <<'PY'
import csv
import sys
import tarfile
from pathlib import Path
temp = Path(sys.argv[1])
dest = Path("report_data/kuma")
with tarfile.open(temp/"results.tar.gz") as archive:
    for member in archive:
        p = Path(member.name)
        if member.isdir() and member.name in ("metrics", "configs"):
            continue
        if not member.isfile() or not (
            member.name in ("jobs.csv", "scores.csv", "evaluation.csv") or
            (p.parent == Path("metrics") and p.suffix == ".csv") or
            (p.parent == Path("configs") and p.suffix == ".yml")
        ):
            raise ValueError(member.name)
        (temp/p).parent.mkdir(exist_ok=True)
        (temp/p).write_bytes(archive.extractfile(member).read())

def rows(path):
    with path.open() as f:
        return {row["run"]:row for row in csv.DictReader(f)}
old = rows(dest/"scores.csv")
new = rows(temp/"scores.csv")
expected = set(Path("lateral10.txt").read_text().splitlines()) | set(Path("lagpair.txt").read_text().splitlines()) | set(Path("tied2.txt").read_text().splitlines()) | set(Path("angular2.txt").read_text().splitlines()) | set(Path("pixel_oja.txt").read_text().splitlines()) | set(Path("diagonal.txt").read_text().splitlines()) | set(Path("conv_oja.txt").read_text().splitlines()) | set(Path("conv_pair.txt").read_text().splitlines())
expected.update(Path("motion5.txt").read_text().splitlines())
expected.update(Path("affine_retry.txt").read_text().splitlines())
expected.update(Path("affine_both.txt").read_text().splitlines())
expected.update(Path("hebb_pool.txt").read_text().splitlines())
if (old.keys() | expected) != new.keys() or any(
    int(r["epochs_done"]) > int(new[n]["epochs_done"]) or
    any(r[k] and not new[n][k] for k in ("epoch200_mvsec_dt1", "eval_mean"))
    for n,r in old.items()
):
    raise RuntimeError("Existing results would be lost. Check the source runs.")
PY
python3 tools/matched_kuma.py "$temp"
python3 tools/min_loss_aee.py "$temp"
python3 tools/index_kuma_results.py "$temp"
python3 - "$temp" <<'PYTHON'
import sys
import tempfile
from pathlib import Path

source = Path(sys.argv[1])
dest = Path("report_data/kuma")
with tempfile.TemporaryDirectory(dir=dest) as tmp:
    for pattern in ("metrics/*.csv", "configs/*.yml", "*.csv", "README.md"):
        for p in source.glob(pattern):
            stage = Path(tmp)/p.name
            stage.write_bytes(p.read_bytes())
            stage.replace(dest/p.relative_to(source))
PYTHON
