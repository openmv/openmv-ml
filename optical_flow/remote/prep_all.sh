#!/usr/bin/env bash
# Download and convert AutoFlow and TartanAir v1 (left images + flow + mask) on a pod with the
# network volume at /workspace. Each unit downloads its zips, converts them straight from the zips,
# then deletes them. Units already converted are skipped, so this can be re-run after a failure.
#
#   bash /workspace/optical_flow/remote/prep_all.sh [parallel units, default 3]
set -uo pipefail

ROOT=/workspace/optical_flow
DATA=/workspace/datasets
RAW=$DATA/raw
PY="/workspace/venv/bin/python -I"
PAR=${1:-3}
WORKERS=${WORKERS:-8}  # conversion processes per unit
AUTOFLOW=https://storage.googleapis.com/autoflow
TARTAN=https://airlab-cloud.andrew.cmu.edu:8080/swift/v1/AUTH_ac8533a83cff4d48bc8c608ad222d330/tartanair
mkdir -p "$RAW" "$DATA/autoflow" "$DATA/tartanair" "$ROOT/logs"

fetch() {  # url dest
    for try in 1 2 3 4 5; do
        aria2c -q -c -x 8 -s 8 --file-allocation=none -d "$(dirname "$2")" -o "$(basename "$2")" "$1" && return 0
        echo "retry $try $1"; sleep 30
    done
    return 1
}

unit() {  # autoflow:<k> | tartanair:<env>/<level>
    local u=$1 done=$DATA/.done/${1//[:\/]/_}
    [ -e "$done" ] && { echo "skip $u"; return 0; }
    case $u in
    autoflow:*)
        local z=$RAW/static_40k_png_${u#autoflow:}_of_4.zip
        fetch "$AUTOFLOW/$(basename "$z")" "$z" &&
        $PY "$ROOT/prep_autoflow.py" --zip "$z" --out "$DATA/autoflow" --workers $WORKERS &&
        rm -f "$z" ;;
    tartanair:*)
        # Two statements: bash expands all words of one `local` before assigning any.
        local k=${u#tartanair:}
        local p=$RAW/${k//\//_}
        fetch "$TARTAN/$k/image_left.zip" "${p}_image_left.zip" &&
        fetch "$TARTAN/$k/flow_flow.zip" "${p}_flow_flow.zip" &&
        fetch "$TARTAN/$k/flow_mask.zip" "${p}_flow_mask.zip" &&
        $PY "$ROOT/prep_tartanair.py" --image-zip "${p}_image_left.zip" --flow-zip "${p}_flow_flow.zip" \
            --mask-zip "${p}_flow_mask.zip" --out "$DATA/tartanair" --workers $WORKERS &&
        rm -f "${p}_image_left.zip" "${p}_flow_flow.zip" "${p}_flow_mask.zip" ;;
    esac || { echo "FAILED $u"; return 1; }
    mkdir -p "$DATA/.done" && touch "$done" && echo "DONE $u"
}
export -f fetch unit
export ROOT DATA RAW PY WORKERS AUTOFLOW TARTAN

{
    for k in 1 2 3 4; do echo "autoflow:$k"; done
    grep flow_flow.zip "$ROOT/remote/tartanair_zipfiles.txt" | cut -d' ' -f1 | sed 's#/flow_flow.zip##; s#^#tartanair:#'
} | xargs -P "$PAR" -I{} bash -c 'unit {}' 2>&1 | while IFS= read -r l; do echo "$(date +%H:%M:%S) $l"; done
echo "ALL DONE"
df -h /workspace | tail -1
du -sh "$DATA/autoflow" "$DATA/tartanair"
