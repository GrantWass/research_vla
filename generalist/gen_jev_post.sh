#!/usr/bin/env bash
# Overnight chain for generalist/JEV.md (2026-11-29): verifier heads now, then run 5 sampling once training ends.
#   setsid nohup bash generalist/gen_jev_post.sh > outputs/gen_jev/post.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=~/lerobot_robot_piper/.venv/bin/python
RUN=${RUN:-outputs/generalist_v2_1w_heldout_rel_lora32_2ep_20261129-2258}
O=outputs/gen_jev
echo "start $(date +%FT%T) run $RUN"
while pgrep -f "[r]eal_robot.gen_jev feats" >/dev/null; do sleep 60; done
$PY -m real_robot.gen_jev train --out $O/v4 || exit 1
$PY -m real_robot.gen_jev train --out $O/v4_notask --notask || exit 1
$PY -m real_robot.gen_jev demo --models $O/v4,$O/v4_notask --out $O/demo_eval.json
echo "heads done $(date +%FT%T); waiting for run 5"
until grep -q "JOB EXIT" $RUN.log; do sleep 300; done
grep "JOB EXIT" $RUN.log
CK=$(ls -d $RUN/checkpoints/[0-9]* | sort | tail -1)
$PY -m real_robot.merge_lora $CK/pretrained_model || exit 1
$PY -m real_robot.gen_jev sample --ckpt $CK/pretrained_model_merged --out $O/calls_run5.npz || exit 1
$PY -m real_robot.gen_jev select --samples $O/calls_run5.npz --models $O/v4,$O/v4_notask --out $O/select_run5.json
$PY -m real_robot.gen_jev skip --samples $O/calls_run5.npz --out $O/skip_run5.json
echo "done $(date +%FT%T)"
