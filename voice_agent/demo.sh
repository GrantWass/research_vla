#!/usr/bin/env bash
# Voice demo: speak a command -> Claude Code plans -> the generalist pi0.5 (run 1) runs each
# step on the close arm, no confirmations -> Claude checks each step and the end result.
#
#   bash voice_agent/demo.sh              # live: the arm moves
#   DRY=1 bash voice_agent/demo.sh        # the policy runs, the arm does not move
#   MIC=<source> bash voice_agent/demo.sh # pick the microphone (python -m voice_agent.speech --list)
#
# Push to talk: Enter, speak, Enter. Typing a command instead also works. q quits.
# Extra flags go to voice_agent.agent (e.g. --effort low, -v).
set -euo pipefail
cd "$(dirname "$0")/.."
CKPT=${CKPT:-outputs/generalist_v1_rel_lora32_2ep_20261122-2237/checkpoints/011124/pretrained_model_merged}
SOCK=${SOCK:-$HOME/.cache/real_robot/gen_run1.sock}

if [ ! -S "$SOCK" ]; then
  echo "starting the policy server (run 1) on $SOCK, ~1-2 min..."
  nohup make policy-server CKPT_HF="$CKPT" POLICY_SOCK="$SOCK" > outputs/server_voice_demo.log 2>&1 &
  for _ in $(seq 60); do [ -S "$SOCK" ] && break; sleep 5; done
  [ -S "$SOCK" ] || { echo "policy server did not come up: see outputs/server_voice_demo.log"; exit 1; }
fi

LIVE=--live
[ -n "${DRY:-}" ] && LIVE=
exec voice_agent/.venv/bin/python -m voice_agent.agent --ckpt "$CKPT" --policy-server "$SOCK" \
  --voice --yes $LIVE ${MIC:+--mic "$MIC"} "$@"
