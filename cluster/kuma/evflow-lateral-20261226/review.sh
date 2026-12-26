#!/bin/bash -l
# Submit each matched checkpoint once. An explicit "test" runs a zero-init smoke check.
set -eo pipefail
umask 077
P=/scratch/$USER/evflow-lateral-20261226
cd "$P/code"
exec 9>"$P/review.lock"
flock -n 9
epochs=(20 50 100 150 200)
if [[ ${1:-} = test ]]; then epochs=(0); fi
mapfile -t runs < <(grep '^s15_' lateral10.txt)
test "${#runs[@]}" = 6
for ep in "${epochs[@]}"; do
    idfile="$P/gt-$ep.id"
    [[ ! -s "$idfile" ]] || continue
    dep=()
    if [[ "$ep" = 200 ]]; then
        ids=()
        for run in "${runs[@]}"; do ids+=("$(cat "$P/runs/$run/train.id")"); done
        dep=("--dependency=afterok:$(IFS=:; echo "${ids[*]}")" --kill-on-invalid-dep=yes)
    elif [[ "$ep" -gt 0 ]]; then
        ckpt=$(printf 'epoch_%04d.pth' "$((ep-1))")
        for run in "${runs[@]}"; do
            test -n "$(find "$P/runs/$run/mlruns" -path "*/artifacts/checkpoints/$ckpt" -size +0c -print -quit 2>/dev/null)" || continue 2
        done
    fi
    j=$(sbatch --parsable "${dep[@]}" --job-name="depth-gt-s15-$ep" --output="$P/logs/gt-$ep-%j.out" "$P/depth.sbatch" "$ep")
    j=${j%%;*}
    [[ "$j" =~ ^[0-9]+$ ]]
    echo "$j" > "$idfile"
    echo "depth GT $ep job $j"
done
