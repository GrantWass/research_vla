# Generalist dataset: lab notebook

Dated entries, newest last. Failures and withdrawn results stay in.

## 2026-11-19: rig change and recording setup

**Rig change (by the operator):**
- A new wrist camera.
- Arms moved to new placements.
- Arm firmware S-V1.8-3 → S-V1.9-1 on both arms.
- A handle fitted to the leader (far) arm.

**Cameras.**
- The RealSense D455 was gone. The new camera is an Orbbec Gemini 305, serial CV2F8610005F, on a USB 3 hub at port 5.4. It works as plain UVC: color on interface 1.4, YUYV/MJPG, 640×480 at 30 fps. Depth is unused.
- `piper_1.json` `cam_wrist` was pointed at it (by id at first, see 11-20).
- `make record-check SKIP_LEADER=1` passed: both cameras at 30 fps, and a 90-frame dataset written, reloaded and decoded.

**Leader on S-V1.9-1.** `make record-check` with the leader:

- **Broadcast works.** The 0xFA broadcast (0x155–0x157) runs at 83 Hz while the leader is moved and tracked the operator.
- **The check's comparison fails.** In 0xFA the leader sends no CAN frames at all, including no 0x2A5–0x2A7 joint feedback, so the check's broadcast-vs-feedback comparison has nothing to compare. The recorder saves the broadcast, so recording is unaffected; the check needs a code change (not done).
- **Restore leaves the arm stuck.** After restore (0xFC) the far arm sat in TEACHING_MODE/START_RECORDING, motors on, ignoring motion. Park aborted three times on the 0.5 rad tracking check, with no motion. `MotionCtrl_2(0x01, 0x01, 0, 0)` did not clear it.
- **Teleop itself works.** Inside `make teleop` and `make record` the session re-enables the leader after restore, and that path worked: `make teleop SECONDS=20` followed with 0.4° lag and the gripper tracked to 70 mm.

**Task list.** `docs/generalist_dataset.md` arrived untracked mid-session. Its record commands called `real_robot.record`, which does not exist, and assumed one dataset per task that later runs append to. The recorder refuses an existing directory. Written:

- `scripts/record_generalist.sh`:
  - one `make record` session per phrasing (28 runs) into `demos/generalist/<task>_p<N>`;
  - resumes into `_b`, `_c` after an early stop;
  - counts only datasets the recorder closed (`meta/episodes` exists; `info.json` alone is rewritten every episode and overcounts after a hard kill);
  - `status` shows the next runs' layouts.
- `teleop.py` now also catches SIGHUP (terminal closed), so the session still parks and finalizes.
- **Bug:** `next` first ran `make record` inside a `while read` loop fed from a here-string. The recorder got the run list as stdin, not the terminal, and refused to start ("stdin is not a TTY"). Fixed by choosing the run inside the loop and recording outside it.

**Hover start/end pose.** The leader's handle hit its base at the fold and was hard to grab.

- **First try (withdrawn).** The first hover was computed by FK: J2 7°, J3 -12°, J5 41.8°, +5 cm, same gripper orientation.
  - The close arm reached it.
  - The far arm did not. Its handle rests on the base at J5 ≈ 21° (the close arm rests at about 34°), so raising J5 pushed the handle into the base and stalled the motor.
  - The shared park pose (J5 36.8°) did the same. It caused the 63 °C J5 spike seen in an earlier park, and very likely the can_piper2 SEND_MESSAGE_FAILED bursts: about 41k error-passive events during stalled moves, and 0 new ones once the stalls stopped.
- **Final.** The operator held the far arm at the pose they wanted. Read off: J2 4.5°, J3 -20.2°, J5 22° (J4/J6 zeroed), z 291 mm.
  - `HOVER_J2_TO_J6` uses it.
  - `home()` is staged: rising, J2/J3 lift first, then the wrist; coming down, the wrist turns first, then J2/J3 lower.
  - `piper_2.json` gets `park_j5` 21°.
  - `keyed_session(hover=True)` is the `make record` default. Arms hold the hover between episodes and park above 55 °C; `--park-between` gives the old behaviour.
- **Live test.** Both arms went to 290/291 mm with the same joints, held 15 s at 35–37 °C, and parked. The far arm's wrist stayed at 20.7°.
- **One unexplained abort.** The first combined test aborted on a single joint read with base = 0 right after a park, and the safety filter stopped the move. It did not recur in three later runs, or in 40 samples around connect, disable and enable.

**Recording.**
- One episode at 14:33 started from the old fold. It is really a duck-in-bowl, labelled "pick up the yellow duck"; the operator asked to discard it, and it was moved to `demos/generalist_discarded/`.
- `pick_duck_p1_b` (2) and `pick_duck_p2` (3), 14:51–14:55, all good.

## 2026-11-20: recording the rest

**USB hub dropout.**
- Overnight, the USB 3 hub carrying both CAN adapters and the Gemini disappeared from the bus. The PC did not reboot.
- After the operator reconnected it:
  - the far arm stopped answering (bus silent, error-passive climbing to 1.1 M), while its lights were on;
  - the Gemini enumerated but delivered no frames.
- **Gemini, two causes:**
  1. Its by-id `video-index0` now pointed at a YUYV-only node, because two Gemini interfaces both claim by-id index0. Fixed by switching `cam_wrist` to the by-path name of interface 1.4.
  2. The camera itself was hung; `v4l2-ctl` streaming also timed out. Fixed by `Device.reboot()` from pyorbbecsdk, with no replug.
- **Far arm:** the operator power-cycled it and reset can_piper2 (`ip link down/up`). It worked after that.

**Recording.** 09:51–10:49, the remaining 75 episodes, one run per phrasing. Totals: 80 episodes, 46,394 frames, 25.8 min.

**Checks.** `scripts/check_generalist.py`, plus frame sheets viewed for all 80. The full output is in `checks/round1_20261120.txt`.
- **Content:** every episode does the instructed task, push directions are consistent, and there are no dropped frames.
- **First pass mis-calibrated (withdrawn).** It flagged 42/48 on a 10° lag threshold. The lag in `rubiks_bowl_v5` (median p95 12.9°, max 35.6°) and `cube_grid_a` (12.0°, 25.2°), whose policies run live, showed that was too strict. Recalibrated: lag over 25°, start more than ±12° off the hover.
- **Final:** 44/80 carry style flags (lag 23, idle 21, start 10, grip0 5) and none have content problems.
- **Not in the data:** explicit recovery demos, and cloth or lighting variation.

**Merge and convert.**
- `scripts/record_generalist.sh merge` now merges all runs into one dataset: `demos/generalist_v1`, 80 episodes, 28 instructions, 29 source datasets.
- Then `convert_dataset` → `demos/generalist_v1_pi05` (conversion log: `outputs/convert_generalist_v1.log`).

## 2026-11-22: run 1 fine-tune started

- Plan for this model (voice system, LoRA recipe, eval, decision rules): [TRAINING.md](TRAINING.md).
- Started 22:37: `generalist_v1_rel_lora32_2ep_20261122-2237`. Base `richardshkim/pi05_piper_banana_v2_full`, LoRA r32, relative actions, LR 1e-4, 2 epochs = 11,124 steps at batch 8. Same recipe as the 016131 cube model.
- Added `demos/generalist_v1_pi05/.convert_done` by hand. The conversion had finished (80 episodes, 44,495 of 46,394 frames); without the marker `finetune_pi05.sh` would delete and redo it.
- Runs next to the idle 016131 policy server: 21.4 / 24.5 GB together, ~3.4 s/step, ~10.5 h.
- Relative action range (q01/q99, deg): J1 -28.6/29.4, J2 -60.7/44.5, J3 -15.5/19.1, J4 -14.6/16.4, J5 -13.1/17.9, J6 -19.3/11.3. Wider in J1, J4 and J6 than cube_grid_all (q01/q99 J4 -6.5/5.3, J6 -6.0/7.9).

## 2026-11-22: command agent (Claude plans, pi0.5 runs subtasks)

- Built `voice_agent/` (README there) plus `real_robot/subtask_run.py` and `real_robot/snapshot.py`. Typed commands for now; local Whisper is the planned voice input.
- **Loop:** snapshot → Claude Opus 5.5 plans subtasks → confirm → each subtask runs pi0.5 until the arm is back at hover → snapshot → Claude checks: next / retry / replan / stop.
- **Subtask end:** the generalist demos all start and end at hover, so "left the hover (> 20°) and came back (< 10°, twice)" ends a subtask, through the runner's `wrap_policy` hook. `runner.py` is unchanged.
- **Prompts:** the planner can only return one of 48 prompts (schema enum, `voice_agent/skills.py`). 12 match recorded phrasings; the rest (including the held-out eval prompts) are marked untried.
- **Separate venv** (`voice_agent/.venv`, uv, anthropic 2.12.0), so nothing touches the LeRobot venv that training uses.
- **Tests:** 18 new, all pass (`tests/test_voice_agent.py`, `tests/test_subtask_run.py`). The SDK accepted the request shape (dummy key → 401).
- **Not yet run:** with a real API key (none set on this PC), the arm, or the generalist checkpoint.

## 2026-11-23: run 1 finished, merged, offline check

- **Training:** `generalist_v1_rel_lora32_2ep_20261122-2237` ended 08:07, exit 0, 11,124 steps in 9.5 h, no errors. Logged loss 0.220 at the start → 0.011 at the end.
- **Merged:** `checkpoints/011124/pretrained_model_merged` (7.0 GB, 66 s on CPU; log `outputs/merge_generalist_v1_011124.log`). Same files and 812 tensors with the same shapes as the cube checkpoint 016131.
  - Every adapter-targeted weight matrix changed except 2 in the language model, which are also unchanged in 016131 (no gradient reaches them).
  - Relative change: action expert 2.0-2.7%, language model 0.8-1.7%, vision encoder 0.8-1.3%.
  - Biases are not LoRA-trained and are identical to 016131's.
- **Offline eval** (`real_robot.offline_eval`, one episode per task, eps 0,3,6,8,11,14,16,19,22,24, 50 frames x 2 seeds; `outputs/generalist_v1_rel_lora32_2ep_20261122-2237_offline_eval/report.md`). Training episodes, so this is fit, not generalization:

  | model | joints (deg) | gripper | t+50 (deg) | direction |
  |---|---|---|---|---|
  | hold still | 4.20 | 0.143 | 8.22 | 0% |
  | run 1 (011124) | **1.09** | 0.029 | 2.04 | 99% |
  | banana base (start point) | 9.24 | 0.170 | 17.28 | 59% |

  - Move size ratio 0.98-1.07 on every joint (1.00 = right size). J1 (base rotation) has the largest error when moving: 7.2 deg at t+50.
  - Seed spread 0.98 deg (base: 4.71).
  - The `make policy` runtime path matches the dataset path (max |diff| 2.4e-07), so the base offset and camera map match training.
  - "Could not remap state dict keys" in the log is the loader's usual fallback; the 016131 eval logs show it too.
- **Next:** serve it (the cube server must stop first; ask its owner), then trained and held-out prompts on the arm.

## 2026-11-23: run 2 (from pi0.5 base) started

- Downloaded `lerobot/pi05_base` (14.5 GB float32, `outputs/download_pi05_base.log`).
- **First launch failed** at policy creation (`outputs/generalist_v1_frombase_rel_lora32_2ep_20261123-1026.log`): pi05_base's config expects cameras `base_0_rgb`, `left_wrist_0_rgb`, `right_wrist_0_rgb` and 32-d state/action, while our data has `base`, `wrist`, 13-d state and 7-d action. Its processors also use `relative_actions_processor` / `absolute_actions_processor`, which the installed LeRobot does not register.
- **Fix:** `outputs/pi05_base_piper/` (README there). It has pi05_base weights (symlink) plus the banana checkpoint's config and processors; banana was fully fine-tuned from pi05_base.
  - Loaded it and compared tensors: embed_tokens (tied to `lm_head`), vision, expert and action_out weights equal pi05_base's, none equal banana's.
- **Started 10:32:** `generalist_v1_frombase_rel_lora32_2ep_20261123-1032`. Same settings as run 1. 3.05 s/step, 21.4 / 24.5 GB with the cube server, done ~20:05.

## 2026-11-23: run 2 finished, merged, compared with run 1

- Training exited 20:01 (11,124 steps). Merged 20:02:
  `outputs/generalist_v1_frombase_rel_lora32_2ep_20261123-1032/checkpoints/011124/pretrained_model_merged`
  (log `outputs/merge_generalist_v1_frombase_011124.log`). Wait, merge and eval ran unattended from
  `outputs/run2_post.sh` (log `outputs/run2_post.log`).
- **Offline eval** (same episodes 0,3,6,8,11,14,16,19,22,24 and frames as run 1's, 2 seeds;
  `outputs/generalist_v1_run1_vs_run2_offline_eval/report.md`). Training episodes, so fit, not
  generalization:

  | model | joints (deg) | gripper | t+50 (deg) | direction | seed spread (deg) |
  |---|---|---|---|---|---|
  | hold still | 4.20 | 0.143 | 8.22 | 0% | |
  | run 2 (011124) | **1.07** | 0.031 | 2.04 | 98% | 0.95 |
  | run 1 (011124) | 1.09 | 0.029 | 2.04 | 99% | 0.98 |
  | pi05_base (run 2 start) | 8.53 | 0.178 | 10.73 | 56% | 2.99 |
  | banana (run 1 start) | 9.24 | 0.170 | 17.28 | 59% | 4.71 |

  - Tie on fit; move size ratio 0.98-1.07 on every joint for both. Run 1's row matches its first eval exactly.
  - Start points: pi05_base undershoots (35-78% of the true move), banana overshoots (1.1-2.0x).
  - Same benign "Could not remap state dict keys / embed_tokens" loader warning as run 1. Run 2's score
    shows the embeddings loaded.
- **Next:** both on the arm, trained + held-out prompts (cube server must stop first; ask its owner).
  Keep whichever does better on held-out prompts.

## 2026-11-23: pre-live checks (no arm)

- **GPU:** the generalist server fits beside the cube server (7.7 GB each, 15.8 / 24.6 GB). The cube
  server does not need to stop. Use its own socket: a server unlinks whatever is at its path, and the
  cube server owns the default `policy.sock`.
- **Prompt swap** (`real_robot/prompt_swap_eval.py`; `outputs/generalist_v1_prompt_swap/report.md`):

  | early frames, 2 seeds | noise (deg) | swap: other task / object (ratio) | paraphrase: same task (ratio) |
  |---|---|---|---|
  | run 1 | 0.89 | 4.38 (4.9) | 1.26 (1.4) |
  | run 2 | 0.89 | 3.03 (3.4) | 1.38 (1.5) |

  - Paraphrase control (`--mode sibling`, `outputs/generalist_v1_prompt_sibling/`): ~1.5x noise, so
    the swap effect is the words, not memorized strings. Run 1 separates tasks a bit more.
  - Picks weakly grounded: duck vs orange swap ratio 2.0-3.1, near its paraphrase ratio 1.5-2.6.
  - Push direction words weak in both: bowl forward/back ignored (ratio ~1); cube left/right only partly.
- **Hover stop** (`real_robot/hover_replay.py`): demos end a median 15 deg from hover, so 20/10/2 fired on
  13/80. At the async check rate (~every 5 frames) `subtask_run` defaults are now 40/30/5: 76/80, all
  after 85% of the episode, none mid-task.
- **Start pose guard:** snapshot reports `hover_dev_deg`; `voice_agent --live` won't start a subtask
  more than 30 deg off hover (happens after a timeout). Planner told chains start empty-handed.
- **Mock end-to-end** (`voice_agent` scripted brain, mock arm, run 1 server on
  `~/.cache/real_robot/generalist.sock`): works, 106 ms/chunk. Fixed three agent defaults on the way:
  config `piper_1_banana.json`, own socket, `--noise-seed 0`. Tests 7 + 12 pass.
- **Not done:** snapshot and runner dry run on the real arm (read-only; check `limit_clips` and
  `max_requested_delta`), then live single subtasks.

## 2026-11-23 23:50: read-only arm check: rig not connected

- **No CAN adapters on USB** (`lsusb`, `/sys/class/net`): `can_piper1` / `can_piper2` don't exist, so no
  snapshot or dry run was possible. Nothing was opened besides one top-camera frame.
- **Wrist camera has no video node.** `/dev/v4l/by-path` lost the port-5.4 entries at 16:31 today. The only
  Orbbec parts left are the top camera's color (5.2) and an "ORBBEC Depth Sensor" on 5.1 with no driver.
  Replug it and check `piper_1.json`'s `cam_wrist` path still matches (it names port 5.4).
- **Top camera framing matches training** (`outputs/prelive_cam_high_20261123-2351.jpg` vs dataset frames:
  same table edge and arm-mount clamp). The room was dark; demos were recorded lit, so test with lights on.
  All five objects were on the table.
- **Note for the dry run:** `runner` without `--live` still calls `PiperBackend.connect()` with motors
  enabled (holds position, sends no targets). Only `real_robot.snapshot` / `record` are fully passive.

## 2026-11-24: live blind A/B, run 1 vs run 2 → keep run 1

- **Setup:**
  - `generalist/ab_trial.py`, session `generalist/trials/ab_20261124/`. Each trial: hover, snapshot, `subtask_run` with voice_agent's live flags (speed 1, execute 8, blend 4, 2 Hz smoothing, seed 0, 900 steps), snapshot.
  - 6 prompts × both models on the same layout, in random order, under a hidden A/B mapping. The operator graded live; `trials.csv` and `grades.csv` are append-only.
  - The cube server was stopped so both generalist servers fit (15.8 GB).
  - The wrist camera now uses PC USB port 6; `piper_1.json` updated.
- **Config change mid-session** (`NOTES.txt`): trial 6 hit a safety abort. Model B's next chunk reversed J2 at ~10°/step, and the next step was 0.561 rad. The operator asked to cap instead of stop, so trials 7+ use `piper_1_clamp.json` for both models. Trial 6 was repeated as trial 13 under the clamp.
- **Result** (A = run 1, banana base; B = run 2, pi05_base):

  | pair | prompt | kind | run 1 | run 2 |
  |---|---|---|---|---|
  | 1 | put the duck in the bowl | trained | success (shaky grasp) | fail: stalled over the duck, timed out |
  | 2 | pick up the orange | trained | success | success |
  | 3 | push the rubik's cube left | trained | success ("ok, not great") | fail ×2: reached out, then retreated J2 35–45° at once (abort; with clamp, 7 clamps, back at hover in 4 s) |
  | 4 | put the orange in the bowl | held-out | success | partial: picked up, never placed |
  | 5 | pick up the needoh | held-out | success | fail: went for the orange first (prompt verified) |
  | 6 | take the duck out of the bowl | held-out | success | fail: grasped, gripper stopped at 56 mm, policy froze ~20 s |

  - Run 1: trained 3/3, held-out 3/3, unsafe 0, returned to hover by itself 4/6. Trials 2 and 11 finished the task but timed out before the hover return.
  - Run 2: trained 1/4, held-out 0.5/3, 1 safety abort, returned to hover 3/7.
- **Decision: keep run 1** (`generalist_v1_rel_lora32_2ep_20261122-2237`, step 011124). It was 6/6 against 1.5/7 with no safety events.
  - This is one trial per cell, so it doesn't measure success rates, but the gap is large and run 2 failed in every category.
  - It contradicts the offline tie (joints 1.07 vs 1.09°): fitting the training frames did not predict closed-loop behaviour. It does agree with the prompt-swap check, where run 1 separated tasks more (4.9 vs 3.4).
- **Failure modes seen** (useful for round 2):
  - *Grasp-width stall* (run 2, trials 1 and 12): the gripper stopped wider on the object than in the demos (56 mm vs 32–40 for the duck). The policy treats that as an unfinished grasp and waits. Try a higher `--grip-effort`; round 2 should grasp objects in more ways.
  - *Early return* (run 2, push): it jumped to the end-of-episode hover return mid-push, the 40–60° J2 drop every demo ends with. Untested hypothesis: replay trial 13's frames through both models offline.
  - *Wrong object* (run 2): weak word grounding on picks, as the prompt-swap check predicted.
  - *Hover-return timeouts* (both): the arm finished the task but didn't settle within 30° of the hover in 900 steps. voice_agent would read that as "timeout", so it needs its own done-check from the cameras (TRAINING.md decision rules).
- **State after the session:**
  - Close arm parked, motors off. Far arm off.
  - Run 2's server stopped; run 1's server running on `~/.cache/real_robot/gen_run1.sock` (voice_agent's default is `generalist.sock`, so pass `--policy-server`).
  - The cube server (016131) is not restarted.
- To do (later): offline replay of the run-2 failure states (trials 12 and 13) through both models to test why run 1 won; plan and caveats in TRAINING.md 'To do (later)'. Live trials don't save mid-run camera frames; add frame logging first.

## 2026-11-24: round 2 merged, run 3 started

- **Round 2:** 30 episodes in 3 sessions (`demos/generalist2/session_{a,b,c}`, merged as `demos/generalist2_v1`; plan in `demos/generalist2/plan.txt`, 9 discarded while recording).
  - 12 pushes (duck right / left / forward, needoh right / left, cube forward).
  - 6 put-downs from holding.
  - 4 place-in-bowl from holding.
  - 8 two-step "X in the bowl and then Y on top" episodes.
- **Checker** (`scripts/check_generalist.py` via symlinks `/tmp/gen2check/session_p*`; sheet `/tmp/gen2check/sheets/session.jpg`):
  - Push and two-step demos are clean.
  - Holding demos are flagged `grip0`, as expected.
  - Worth a look: session_a ep0 (push the duck right) opens to 99 mm mid-push. session_c ep8 (set the needoh down) opens only to 48 mm and ends low (196 mm), 5 s idle.
- **Merged** `demos/generalist_v2` = generalist_v1 + generalist2_v1 (110 episodes, 64,176 frames; `outputs/merge_generalist_v2.log`). **Converted** to `demos/generalist_v2_pi05` (61,327 frames after trim, 41 prompts; 42 min; `outputs/convert_generalist_v2.log`).
- **Run 3 started 20:08:** `outputs/generalist_v2_rel_lora32_2ep_20261124-2008`. Banana base, run 1's recipe, 15,332 steps at ~3.2 s, done ~11-25 09:45. TRAINING.md "Run 3".

## 2026-11-26: run 3 merged and evaluated offline

- Run 3 finished 11-25 09:12 (exit 0). Stopped the run 1 server (`gen_run1.sock`, with the owner's OK), merged 015332.
- Offline: round 1 eps run 3 0.92 vs run 1 1.03 deg (no forgetting); round 2 eps 0.78 vs 5.13 (trained-on).
- Prompt swap 4.4 vs paraphrase 1.4 (run 1 4.6 vs 1.4). Added duck/needoh left/right swaps to
  `prompt_swap_eval.py`. Direction words: ratios 1.6-4.9, better than run 1 on cube left / needoh, but the
  swapped prompt still pushes the recorded way (cos 0.85-0.97): scene-driven. pick_duck grounding still weak.
- Next: live A/B run 3 vs run 1; push left vs right from one layout. TRAINING.md "Run 3 results".


- **Serving run 3** (2026-11-26 17:51) on `~/.cache/real_robot/generalist.sock` (pid 3577231, 8 GB, log `outputs/serve_run3.log`). Stop: `make policy-server-stop POLICY_SOCK=$HOME/.cache/real_robot/generalist.sock`.

## 2026-11-26: voice_agent ready for run 3 (offline)

- **Hover stop on round 2:** 11/30 demos fire (round 1 76/80). Pushes end 60-83 deg off hover, put-downs and
  stacks 15-43. No premature fires. Round-2 skills will end by the step cap: voice_agent caps push 1050,
  put down 900, stack 2400 (`skills.MAX_STEPS`), and Claude's check is told timeouts are normal for them.
- **Skills** (`voice_agent/skills.py`): put down, stack (3 trained pairs), duck/needoh pushes; round-2
  phrasings in TRAINED, "blue needoh" mapped to the recorded "needoh" strings, "put down the orange" ->
  "drop the orange" (offline: 1.2x noise, `outputs/putdown_wording/`).
- **Holding:** after a pick / take-out of X, the plan may do "put down X" or "put X in the bowl"; the
  agent no longer drops the object before those (`may_start_holding`). A retry still starts empty-handed.
  Planner and check prompts updated.
- **Tests:** test_voice_agent 19 (voice_agent venv), test_subtask_run 8 (repo .venv), all pass.
  Mock dry run through the run 3 server: 115 ms/chunk, wordings mapped, caps 900/1050 applied.
- **Round 3 recording:** end every demo at the hover.

## 2026-11-26: run 4 started (one wording per task)

- `demos/generalist_v2_1w_pi05` = `generalist_v2_pi05` via `cp -al`; rewrote only `meta/tasks.parquet` and
  `meta/episodes/*` task lists (files replaced, not edited, so the source stays intact: still 41 wordings).
  16 round-1 paraphrases -> voice_agent's phrasing; 25 distinct wordings over the 110 episodes, checked by
  loading the dataset.
- Run 4 started 18:10: `outputs/generalist_v2_1w_rel_lora32_2ep_20261126-1810`, run 3's recipe, 15,332 steps at
  ~3.07 s, done ~11-27 07:15. Run 3 server stays up (21.4 / 24.5 GB). TRAINING.md "Run 4".

## 2026-11-28: run 4 (one wording) vs run 3, offline

- Run 4 finished 11-27 07:15 (exit 0), merged 015332.
- Round-1 offline error: Claude's wordings run 4 0.89 vs run 3 1.30; recorded wordings 1.23 vs 0.92; round 2
  0.76 vs 0.78. Each is better on the wording it trained with (training frames: memorized pairing).
- Prompt swap ratio 4.1 both. Never-seen paraphrases: ratio 1.0 both (no extra robustness from variety).
- No offline evidence either way on dilution; next: live A/B run 4 vs run 3 with voice_agent's wordings.
  TRAINING.md "Run 4 results".


## 2026-11-28: docs consolidated

- TRAINING.md now opens with a Status section: all four runs, what we know, voice_agent state, next arm tests, reproduce commands.
- Scripts landed in the repo: `generalist/make_single_wording.py` (rebuilds run 4 data; checked identical to `generalist_v2_1w_pi05`), `prompt_swap_eval.py --mode novel` (was `outputs/novel_eval.py`). README.md points to round 2.

## 2026-11-30: JEV-style verifier and call skipping on the generalist (offline)

- Run 5 = run 4's recipe without 18 held-out episodes (`generalist/heldout.json`), finished 11-30 09:47. Write-up and
  tables: `generalist/JEV.md`.
- 3 denoising steps instead of 10: same error (0.0646 vs 0.0658), sampling 194 vs 425 ms.
- Task-conditioned verifier v4: no significant best-of-16 gain (0.0643 vs 0.0658 single; oracle 0.047). It ignores
  the instruction.
- Skipping: the plan-tracking rule and a small JEV-like classifier skip 25-40% of calls for +5-15% error; random
  skipping costs about twice as much. Camera features don't help offline; full DINOv2 input overfits.
- 3 steps + 25% skipped is about 0.58 of today's GPU time. Next: a live shadow run, and an A/B of 3 vs 10 steps.

## 2026-11-30 pm: no-arm follow-ups

- Shadow skip proxy (real_robot/skip_proxy.py) tested via replay through the compiled run 3 server: would skip 55-68%, 79-96% of skips within 0.02 rad.
- Compiled 3 steps: 88 vs 112 ms per call.
- Done detector: fires on stacks and bowl tasks 3-44 frames before the end, misses most pushes.
- Verifier v6 (swapped prompts): no gain; verifier line closed.
- Arm session plan: generalist/JEV.md "Live-ready pieces".

## 2026-11-30: router brain

- --brain router maps commands onto trained prompts without Claude and falls back to Claude for anything unclear (voice_agent/router.py, README).
- Tests: test_voice_router 6 (all 41 trained phrasings route), test_voice_agent 19, test_subtask_run 8, all pass. Mock dry runs routed and fell back as expected.

## 2026-11-30 evening: router v2 and JEV round 2 (no arm)

- Router: ignores harmless words (logged), takes roles from cue words (word order is free), resolves "it"; meaning
  words go to Claude. Commit aee2bba.
- Shadow proxy fixed: would-be skips now age the chunk. Corrected replay skip rates are 28-33% (earlier 55-68% was
  wrong). Act mode passed a mock run. The proxy saves DINOv2 embeddings for training a closed-loop camera judge.
- Negative results: the spread of 2 noises as uncertainty; choosing the horizon at call time.
- Partial calls (cached prefix + 3-step denoise, about 10-15% of a call): 0.0688 against reuse 0.0800, fresh 0.0656.
- 3 steps is not damped; 1 step overshoots (+40% speed), so don't use it. Details: generalist/JEV.md "Round 2".

## 2026-11-30 night: partial-call server

- real_robot/partial_policy.py + skip_proxy --partial. Partial calls take 14-22 ms against 105 ms for a full call; mock run averaged 59 ms per call (about half of today). Ready for the arm; see generalist/JEV.md.

## 2026-12-01: live blind A/B, run 3 vs run 4 → both far below run 1; run 1 control next

- **Setup:** `generalist/ab_trial.py init ab_run3_run4_20261201 --arms run3_run4` (ARM_TESTS.md test 1). Config
  `piper_1_banana.json` (stop mode: a step over 0.5 rad aborts; 11-24 switched to `piper_1_clamp.json` from trial 7).
  8 prompts × both models, same layout per pair, random order, hidden mapping, graded live by the operator.
  Copies of the records: `generalist/results/ab_run3_run4_20261201/`.
- **Rig trouble first (not counted):** the CAN adapters were unplugged at the start. The wrist camera (Gemini 305)
  dropped off USB mid-trial several times: hub port 6.4 (USB error -71), then PC port 5, where it fell back from
  SuperSpeed to USB 2 and came back as port 9 on the same connector. Two session attempts were thrown away
  (`trials/ab_run3_run4_20261201_attempt1`, `_attempt2`) and interrupted trials moved to `_interrupted/`.
  `piper_1.json` now lists `port 5|port 9` for `cam_wrist`, and `real_robot/cameras.py` `resolve_device` opens
  whichever path exists. The cable still needs strain relief: a drop mid-trial still kills that trial.
- **Result** (A = run 4, one wording; B = run 3, 41 wordings):

  | pair | prompt | kind | run 3 | run 4 |
  |---|---|---|---|---|
  | 1 | put the duck in the bowl | round 1 | fail: stopped ~one duck height above it, timed out | fail: same |
  | 2 | pick up the yellow duck (orange beside it) | round 1 | **unsafe**: erratic, nearly fell back toward the operator | fail: shook at the hover, then went for the orange |
  | 3 | take the orange out of the bowl | round 1 | partial: reached it, grip too gentle to lift | partial: same, faster |
  | 4 | push the rubik's cube left | round 1 | fail: rocking, safety abort (J1 -0.52 rad in one step) | fail: rocking, getting more aggressive, abort (J1 -0.50) |
  | 5 | push the rubik's cube right (same layout) | round 1 | fail: rocking, abort (J1 -0.50) | fail: hovered over the cube (an unrecorded earlier attempt pushed it *left*, hard) |
  | 6 | push the duck left | round 2 | fail: started to, then rocked hard | fail: rocked between the duck and the hover |
  | 7 | duck in the bowl, then needoh on top | round 2 | partial: duck in, needoh almost | partial: duck in, never went for the needoh |
  | 8 | put the orange in the bowl | held-out | partial: lifted it slightly, timed out | **success**, nearly back at hover |

  - Run 4: 2.0 / 8 (round 1 0.5/5, round 2 0.5/2, held-out 1/1), unsafe 0.
  - Run 3: 1.5 / 8 (round 1 0.5/5, round 2 0.5/2, held-out 0.5/1), unsafe 1.
- **Run 3 vs run 4:** no real difference: they differ by one cell, and 8 pairs only show large gaps. By the
  pre-set rule (unsafe is a veto; on a tie keep run 4) **run 4 is the pick of the two**, but neither is fit to deploy.
- **The bigger finding: both are far below run 1.** On the prompts the 11-24 session shared, run 1 went: duck in the
  bowl success, push the cube left success, orange in the bowl success. Today both models failed the first two, and
  only run 4 did the third. New failure modes not seen on 11-24 with run 1: shaking and rocking at or near the
  hover (pairs 2, 4, 5, 6), three J1 safety aborts on cube pushes, and stalling one object-height above the target.
- **Two explanations, not yet separated:**
  1. Round 2's 30 demos (12 pushes that end 60-83° off the hover, holding demos) hurt closed-loop behaviour on round-1
     skills, though offline error said otherwise (0.92 vs 1.03). Offline error has misled us before (run 1 vs 2).
  2. The rig changed since 11-24: the wrist camera moved ports and was flaky today. Camera views at the hover look
     the same as on 11-24, and the runner code and gripper effort (1000) are unchanged.
- **Next: a run 1 control on today's rig** (see TRAINING.md Status). If run 1 still does its 11-24 tasks, the
  regression is in runs 3/4 (round 2 data): keep run 1 for round-1 skills. If run 1 also fails, fix the rig first.
- **State after the session:** arm 1 parked, motors off. Run 3 and run 4 servers stopped; no generalist server
  running.

## 2026-12-01 pm: why run 1 did better (offline, from the A/B logs)

Scripts and output: `generalist/results/run1_vs_run34_20261201/` (`rock.py`, `same_input.py`, `same_input.json`).
- **Cameras unchanged:** mean RGB of the policy's first frames, 11-24 vs 12-01: cam_high 142/138/137 vs 141/139/138,
  wrist (top band, background) 133/136/137 vs 132/136/139. Same resolution, and the same view by eye.
- **Wrist camera on 12-01:** 3 unplanned dropouts plus 1 short reconnect, all in the two thrown-away attempts
  (12:38 stale frames, 12:40 hub disconnect, 13:03 fell to USB 2, 13:14 reconnected in 4 s). **None during the 16
  graded trials** (13:20-14:06): the graded results are not camera faults.
- **Closed-loop logs (trajectory.npz):** reversals of 3°+ on J1-J3 per 10 s: run 1 2.6, run 2 4.3, run 3 8.8,
  run 4 6.6. Almost all of it is pushes: runs 3/4 19-28 per 10 s on 5 of 6 push trials (J2 swinging ~20↔55°),
  run 1's push 3.6, and run 2's failed push on 11-24 18.4, the same mode. On non-push tasks runs 3/4 move at
  7-8 °/s against run 1's 12-20 °/s: slow, then stall.
- **Same input, first call** (each trial's first frame and joints, 4 noise seeds, all three models):
  - Run 1 on 12-01 frames looks like run 1 on 11-24 frames (non-push reach 18.5° vs 18.5°), so the start
    observation hasn't drifted.
  - On picks, runs 3/4 barely move in the first chunk ("pick up the orange" 1.5-3° vs run 1 7-8°; needoh 4-6° vs
    13-15°). Pushes: run 1 reaches further (42-51° vs 35-47°).
  - Otherwise the first chunks are similar: the rocking builds up in closed loop, not on the first call.
- **Reading:** the rig is not the likely cause. Runs 3/4 differ from run 1 by the 30 round-2 demos (and 15.3k vs
  11.1k steps). A plausible mechanism, not shown: the round-2 pushes end 60-83° off the hover, so mid-push the
  model flips between "push down" and "return", which is the J2 rocking.
- **Next:** live blind A/B run 1 vs run 4 on the same 8 prompts. It is the direct test, and the logs say the rig
  isn't the confound.
