#!/usr/bin/env bash
# LeRobot venv on aarch64 + CUDA 13 (DGX Spark / ASUS GX10, NVIDIA GB10, sm_121).
# requirements/lerobot.txt is an x86_64 CUDA 12 freeze; here torch/torchvision come from PyTorch's
# cu130 index and every other pin is kept, minus the CUDA 12 runtime wheels torch brings itself.
#   UV=.tools/bin/uv bash scripts/rig/lerobot_aarch64.sh .venv-lerobot
set -euo pipefail
cd "$(dirname "$0")/../.."
LR=${1:-.venv-lerobot}
UV=${UV:-uv}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}
[ -x "$LR/bin/python" ] || "$UV" venv --python 3.10 "$LR"
"$UV" pip install --python "$LR/bin/python" --index-url "$TORCH_INDEX" torch==2.10.0 torchvision==0.25.0
REQ=$(mktemp)
grep -vE '^(torch|torchvision|torchcodec|triton|nvidia-|cuda-)' requirements/lerobot.txt > "$REQ"
"$UV" pip install --python "$LR/bin/python" -r "$REQ" \
  --extra-index-url "$TORCH_INDEX" --index-strategy unsafe-best-match
rm -f "$REQ"
"$LR/bin/python" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
