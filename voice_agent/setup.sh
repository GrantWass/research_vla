#!/usr/bin/env bash
# Make voice_agent/.venv with the Claude SDK. Separate from the LeRobot venv on purpose:
# the agent only runs real_robot.* as subprocesses, so nothing here can change the
# packages training and the policy server use.
#   bash voice_agent/setup.sh
set -euo pipefail
cd "$(dirname "$0")"
UV=${UV:-$HOME/.local/bin/uv}
[ -x .venv/bin/python ] || "$UV" venv --python 3.10 .venv
"$UV" pip install --python .venv/bin/python -q anthropic faster-whisper nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
.venv/bin/python -c "import anthropic; print('anthropic', anthropic.__version__)"
