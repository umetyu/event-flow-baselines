#!/bin/bash -l
set -eo pipefail
umask 077
P=/scratch/$USER/evflow-depthgn-20261224
cd "$P/code"
export EVFLOW_DATA="$HOME/evflow-data"
source /scratch/$USER/evflow-kuma-tools/env.sh
exec 8>"$P/test-submit.lock"
flock -n 8
if [[ ! -s "$P/test.id" ]]; then
    id=$(sbatch --parsable --qos=academic -p mig12gb,mig24gb,l40s -A master -c 4 --mem=22G --gres=gpu:1 --exclude=kl001,kl013 --time=00:20:00 --export=ALL --job-name=check-depthgn --output="$P/logs/check-%j.out" "$P/test.sh" 2>>"$P/test-submit.log") || { tail -10 "$P/test-submit.log"; exit 1; }
    id=${id%%;*}
    [[ "$id" =~ ^[0-9]+$ ]]
    echo "$id" > "$P/test.id"
    echo "$id GPU check"
fi
