#!/usr/bin/env bash
# After gen_jev_post.sh: sample run 5 on 24 training episodes (labels), then train/score the JEV-like skip judge.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=~/lerobot_robot_piper/.venv/bin/python; O=outputs/gen_jev
CK=outputs/generalist_v2_1w_heldout_rel_lora32_2ep_20261129-2258/checkpoints/012656/pretrained_model_merged
while pgrep -f "[g]en_jev_post.sh" >/dev/null; do sleep 60; done
$PY -m real_robot.gen_jev sample --quick --n 2 --ckpt $CK --episodes 0,5,9,14,17,21,25,29,33,37,41,45,49,53,57,61,64,68,72,76,80,86,90,102 --out $O/calls_run5_train.npz || exit 1
$PY -m real_robot.gen_jev judge --train $O/calls_run5_train.npz --samples $O/calls_run5.npz --out $O/judge_run5.json
echo "judge done $(date +%FT%T)"
