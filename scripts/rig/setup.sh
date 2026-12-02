#!/usr/bin/env bash
# Set up a new computer for the Piper generalist + voice agent. Step by step: NEW_MACHINE.md.
#
#   sudo bash scripts/rig/setup.sh sudo     # 1. system packages, CAN names, camera/USB rules, groups (once)
#   bash scripts/rig/setup.sh user          # 2. uv, the three venvs, Claude Code, rig.env (no sudo)
#   bash scripts/rig/setup.sh fetch         # 3. checkpoint + gated tokenizer from the old robot PC (SRC=user@host)
#   make rig-probe                          # 4. pick the cameras -> real_robot/configs/local.json
#   make rig-doctor                         # 5. everything green?
#
# Every step is safe to rerun. Nothing here moves an arm.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
STEP=${1:-help}
SRC=${SRC:-csce990@100.90.226.52}          # old robot PC (Tailscale), for `fetch`
SRC_REPO=${SRC_REPO:-research_vla}         # its checkout, relative to its home
say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

set_env() {  # set_env KEY VALUE: write/replace one line of rig.env (Makefile-safe: no quotes)
  touch rig.env
  if grep -q "^$1=" rig.env; then sed -i.bak "s|^$1=.*|$1=$2|" rig.env && rm -f rig.env.bak
  else echo "$1=$2" >> rig.env; fi
}

case "$STEP" in
sudo)
  [ "$(id -u)" -eq 0 ] || { echo "run with sudo: sudo bash $0 sudo"; exit 1; }
  USER_NAME=${SUDO_USER:-$USER}
  say "apt packages"
  apt-get update -q
  apt-get install -y -q git curl rsync build-essential can-utils iproute2 alsa-utils pulseaudio-utils \
    v4l-utils ffmpeg libgl1 libglib2.0-0 usbutils
  say "CAN adapters -> can_piper1 / can_piper2 at 1 Mbit/s, on every boot and replug"
  bash real_robot/can_persist.sh
  say "Orbbec camera USB rule (wrist camera)"
  install -m 644 scripts/rig/99-obsensor-libusb.rules /etc/udev/rules.d/
  udevadm control --reload-rules && udevadm trigger
  say "groups for $USER_NAME: dialout video audio plugdev"
  for g in dialout video audio plugdev; do getent group $g >/dev/null && usermod -aG $g "$USER_NAME"; done
  if ! command -v nvidia-smi >/dev/null; then
    echo "!! no NVIDIA driver. Install one: ubuntu-drivers install (then reboot). pi0.5 needs it."
  fi
  echo
  echo "Done. Unplug and replug both USB-CAN adapters (or reboot), and log out and in for the groups."
  echo "Next, as yourself (no sudo): bash scripts/rig/setup.sh user"
  ;;

user)
  [ "$(id -u)" -ne 0 ] || { echo "run this step without sudo"; exit 1; }
  # Self-contained: uv, its Pythons and cache, every venv and the HF cache live under the repo
  # (.tools/, .venv*, .hf/). Only Claude Code installs per user (~/.local/bin, login in ~/.claude).
  T="$REPO/.tools"
  export UV_INSTALL_DIR="$T/bin" UV_PYTHON_INSTALL_DIR="$T/python" UV_PYTHON_BIN_DIR="$T/bin" UV_CACHE_DIR="$T/uv-cache" \
         UV_NO_MODIFY_PATH=1 UV_PYTHON_PREFERENCE=only-managed HF_HOME="$REPO/.hf"
  say "uv -> .tools/bin"
  [ -x "$T/bin/uv" ] || curl -LsSf https://astral.sh/uv/install.sh | sh
  UV="$T/bin/uv"
  "$UV" python install 3.10
  set_env HF_HOME "$REPO/.hf"

  say "repo venv (.venv): piper_sdk, OpenCV"
  [ -x .venv/bin/python ] || "$UV" venv --python 3.10 .venv
  "$UV" pip install --python .venv/bin/python -r requirements/robot.txt
  "$UV" pip install --python .venv/bin/python --no-deps pyorbbecsdk2==2.1.2 || echo "!! pyorbbecsdk2 not installed (only needed for orbbec:<serial> cameras)"

  say "LeRobot venv (.venv-lerobot: pi0.5 policy server + runner), ~6 GB of wheels"
  LR=${LEROBOT_VENV:-$REPO/.venv-lerobot}
  [ -x "$LR/bin/python" ] || "$UV" venv --python 3.10 "$LR"
  if [ "$(uname -m)" = x86_64 ]; then
    "$UV" pip install --python "$LR/bin/python" -r requirements/lerobot.txt
  else
    # aarch64 (DGX Spark / GX10, GB10): torch from PyTorch's CUDA 13 index, then the same freeze minus
    # the x86 CUDA 12 wheels (scripts/rig/lerobot_aarch64.sh)
    UV="$UV" bash scripts/rig/lerobot_aarch64.sh "$LR"
  fi
  set_env LEROBOT_PY "$LR/bin/python"

  say "voice agent venv (Claude SDK, faster-whisper)"
  UV="$UV" bash voice_agent/setup.sh

  say "Claude Code (the agent's planner: headless claude -p on your login)"
  if ! command -v claude >/dev/null && [ ! -x "$HOME/.local/bin/claude" ]; then
    curl -fsSL https://claude.ai/install.sh | bash
  fi
  CL=$(command -v claude || echo "$HOME/.local/bin/claude")
  set_env CLAUDE_BIN "$CL"
  "$CL" --version || true

  grep -q "^GENERALIST_CKPT=" rig.env || set_env GENERALIST_CKPT outputs/generalist_v1_rel_lora32_2ep_20261122-2237/checkpoints/011124/pretrained_model_merged
  grep -q "^GENERALIST_SOCK=" rig.env || set_env GENERALIST_SOCK "$REPO/.run/gen_run1.sock"
  echo
  echo "rig.env now:"; sed 's/^/  /' rig.env
  echo
  echo "Log in to Claude once (interactive): run  $CL  and use /login, then /exit."
  echo "Next: bash scripts/rig/setup.sh fetch"
  ;;

fetch)
  CKPT=$(grep '^GENERALIST_CKPT=' rig.env 2>/dev/null | cut -d= -f2-)
  CKPT=${CKPT:-outputs/generalist_v1_rel_lora32_2ep_20261122-2237/checkpoints/011124/pretrained_model_merged}
  case "$CKPT" in /*) echo "GENERALIST_CKPT is absolute ($CKPT): copy it yourself"; exit 1;; esac
  say "checkpoint (7 GB) from $SRC:$SRC_REPO/$CKPT"
  mkdir -p "$CKPT"
  rsync -a --info=progress2 "$SRC:$SRC_REPO/$CKPT/" "$CKPT/"
  say "HF cache: PaliGemma tokenizer (gated on the Hub) + Whisper small.en"
  HUB=$REPO/.hf/hub
  mkdir -p "$HUB"
  for m in models--google--paligemma-3b-pt-224 models--Systran--faster-whisper-small.en; do
    rsync -a "$SRC:.cache/huggingface/hub/$m" "$HUB/" || echo "!! $m not copied (Whisper downloads itself; PaliGemma needs huggingface-cli login)"
  done
  echo "Next: make rig-probe"
  ;;

check)
  exec python3 -m real_robot.rig_doctor "${@:2}"
  ;;

*)
  sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
  ;;
esac
