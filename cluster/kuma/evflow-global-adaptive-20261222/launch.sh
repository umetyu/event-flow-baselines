#!/bin/bash -l
set -eo pipefail
umask 077
P=/scratch/$USER/evflow-global-adaptive-20261222
cd "$P/code"
export EVFLOW_DATA="$HOME/evflow-data"
source /scratch/$USER/evflow-kuma-tools/env.sh
exec 8>"$P/test-submit.lock"
flock -n 8
if [[ ! -s "$P/test.id" ]]; then
    id=$(sbatch --parsable --qos=academic -p l40s -A master -c 8 --mem=32G --gres=gpu:1 --exclude=kl001,kl013 --time=00:10:00 --export=ALL --job-name=check-global-adaptive --output="$P/logs/check-%j.out" "$P/test.sh" 2>>"$P/test-submit.log") || { tail -10 "$P/test-submit.log"; exit 1; }
    id=${id%%;*}
    [[ "$id" =~ ^[0-9]+$ ]]
    echo "$id" > "$P/test.id"
    echo "$id GPU check"
fi
bash "$P/submit.sh"
