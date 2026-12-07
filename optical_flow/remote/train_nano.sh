#!/usr/bin/env bash
# Train NanoFlowNet and NanoFlowNet-s from scratch in parallel on one GPU (train_nano.py: float
# until the plateau schedule stops, then the QAT fine-tune). Builds the TartanAir gray caches with
# office and office2 held out first (once, into datasets/cache/h2/). Output to the container log
# (RunPod UI, Logs -> Container), lines prefixed with the run name, and to runs/<name>/train.log.
#
#   bash /workspace/optical_flow/remote/train_nano.sh v7 --arch bn --steps 500000 --n6-dark n6_dark.npz
set -uo pipefail
ROOT=/workspace/optical_flow
D=/workspace/datasets
PY="/workspace/venv/bin/python -I -u"
TAG=${1:-v7}; shift || true
H2=$D/cache/h2
out() { sed -u "s/^/[$1] /" > /proc/1/fd/1; }

if [ ! -f "$H2/tartanair_gray_train/names.txt" ]; then
    $PY $ROOT/build_tartanair_cache.py --src $D/tartanair --out $H2 --stride 15 \
        --holdout office office2 --workers "$(nproc)" 2>&1 | out build_cache
fi

mkdir -p "$ROOT/runs"
for v in nanoflownet nanoflownet-s; do
    name=${v//-/_}_$TAG
    ($PY "$ROOT/train_nano.py" --variant $v --cache $D/cache/autoflow_s050_gray \
        --cache2 $H2/tartanair_gray_train --val-cache2 $H2/tartanair_gray_val \
        --out "$ROOT/runs/$name" "$@" 2>&1 | grep --line-buffered -v -e '^W0000' -e '^I0000' | out "$name") &
    sleep 60  # stagger the cache uploads to the GPU
done
wait
echo "[train_nano] all runs finished" > /proc/1/fd/1
