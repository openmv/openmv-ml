#!/usr/bin/env bash
# Set up the optical flow training environment on a RunPod pod. Everything goes on the network
# volume (/workspace), so later pods only need to run this again to check it (idempotent).
#
#   bash /workspace/optical_flow/remote/setup.sh
set -euo pipefail

ROOT=/workspace/optical_flow
VENV=/workspace/venv
cd "$ROOT"

if [ ! -x "$VENV/bin/python" ]; then
    python3 -m venv "$VENV"
fi
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q "tensorflow[and-cuda]==2.18.1" "tf_keras==2.18.0" \
    "tensorflow-model-optimization==0.8.1" "dm-tree==0.1.10" \
    "numpy<2.1" "opencv-python-headless==4.11.0.86" "scipy" "pyyaml" "tqdm"

clone() {  # url dir commit
    if [ ! -d "$2/.git" ]; then
        git clone -q "$1" "$2"
    fi
    git -C "$2" fetch -q origin "$3" 2>/dev/null || true
    git -C "$2" checkout -q "$3"
}
clone https://github.com/tudelft/nanoflownet.git nanoflownet/upstream e1ccbd49eb2cf02c97884409a3918dab3814e88f
git -C nanoflownet/upstream submodule update -q --init nanoflownet-cnns

"$VENV/bin/python" -I -c "import tensorflow as tf; print('TF', tf.__version__, tf.config.list_physical_devices('GPU'))"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
nproc
