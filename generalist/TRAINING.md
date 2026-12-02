# Generalist pi0.5: training and use plan

What we do with the generalist data (round 1 `demos/generalist_v1`, see
[README.md](README.md); round 2 `demos/generalist2`, plan in `demos/generalist2/plan.txt`):
how the model is trained, how it fits the voice system, and how we decide it works.
Day-by-day results go in [NOTEBOOK.md](NOTEBOOK.md); the run sections below have the details.

## Status (2026-12-01)

**Runs.** All are LoRA r32, relative actions, LR 1e-4, 2 epochs, batch 8. Offline error is the mean
J1-J6 error over the 50-step chunk on recorded frames (training frames: a sanity check, not a
success rate). Checkpoints are `outputs/<run>/checkpoints/<last>/pretrained_model_merged`.

| Run | Output | Data | Base | Wordings | Offline (round-1 eps) | Live |
|---|---|---|---|---|---|---|
| 1 | `generalist_v1_rel_lora32_2ep_20261122-2237` | round 1 (80) | banana | 28 | 1.09 | 6/6 (A/B 11-24) |
| 2 | `generalist_v1_frombase_rel_lora32_2ep_20261123-1032` | round 1 (80) | pi05_base | 28 | 1.07 | 1.5/7, 1 abort |
| 3 | `generalist_v2_rel_lora32_2ep_20261124-2008` | rounds 1+2 (110) | banana | 41 | 0.92 (run 1: 1.03) | 1.5/8, 1 unsafe (A/B 12-01) |
| 4 | `generalist_v2_1w_rel_lora32_2ep_20261126-1810` | rounds 1+2 (110) | banana | 25, one per task | 0.89 on Claude's wording (run 3: 1.30) | 2.0/8, 0 unsafe (A/B 12-01) |

**What we know.**
- Banana base beats pi05_base on the arm (run 1 vs run 2), though they tie offline. Offline error
  did not predict live behaviour; the prompt-swap test did (run 1 separated tasks more).
- Adding round 2 (run 3) did not hurt round-1 tasks offline (0.92 vs 1.03).
- All runs read the prompt: changing the task or object moves the chunk 4-5x noise, a paraphrase
  ~1-1.5x. Weak spots in every run: push direction words (mostly the layout decides; bowl
  forward/back ignored) and "pick up the duck".
- **One wording vs many (run 4 vs run 3):** no offline evidence either way. Each model fits best
  on the wording it trained with. Both separate tasks equally (ratio 4.1), and both treat
  never-seen paraphrases like the trained wording (ratio 1.0), so 41 wordings bought no measurable
  robustness. voice_agent only sends one wording, so run 4 is a reasonable default if live ties.
- **Round-2 skills rarely end at the hover:** the hover stop fires on 76/80 round-1 demos but 11/30
  round-2 demos (pushes end 60-83 deg off the hover). voice_agent caps push 1050 / put down 900 /
  stack 2400 steps; Claude's check judges those from the images. Record round 3 ending at the hover.

**voice_agent** (`voice_agent/`, README there) supports round 2: put down, put in the bowl right
after a pick (the object is kept, not dropped), stacks of the 3 recorded pairs, duck and needoh
pushes. Planner names map to recorded wordings (`skills.TO_TRAINED`). Tests: `test_voice_agent` 19
(voice_agent venv), `test_subtask_run` 8 (repo `.venv`). Mock dry run through the run 3 server works.

**Serving now (12-01):** nothing (run 3 and run 4 servers stopped after the A/B).

**Live A/B run 3 vs run 4 (2026-12-01, NOTEBOOK):** run 4 2.0/8, run 3 1.5/8 with 1 unsafe. That is a tie;
by the pre-set rule run 4 is the pick of the two. But **both are far below run 1** (6/6 on 11-24): both failed
duck-in-bowl and push-cube-left, which run 1 did, and both rocked and shook near the hover, with three J1 safety
aborts on cube pushes. Either round 2's data hurt closed-loop behaviour, or the rig changed since 11-24.
**Don't switch voice_agent to run 3 or run 4 yet.**

**Next, on the arm:**

1. **Run 1 control on today's rig** (decides which explanation holds). Serve run 1
   (`generalist_v1_rel_lora32_2ep_20261122-2237/checkpoints/011124/pretrained_model_merged`) next to run 4, and run
   the 11-24 prompts both share: put the duck in the bowl, push the rubik's cube left, put the orange in the bowl,
   pick up the orange. Blind A/B run 1 vs run 4 with `ab_trial.py` (needs a `run1_run4` preset).
   - Run 1 still works → the regression is in runs 3/4. voice_agent uses run 1 for round-1 skills. Offline: replay
     today's failure frames (rocking, hover stall) through runs 1 and 3, and look at what round 2 changed (push
     demos end off the hover).
   - Run 1 fails too → the rig changed. Check the wrist camera (cable, mount, image vs the training data) and the
     arm before more model tests.
2. Fix the wrist camera cable (it drops off USB mid-trial) before any long session.
3. The ARM_TESTS.md "Later" tests (router, skip, steps, partial) all use run 3 as their baseline: hold them until
   step 1 picks a working model.

**Reproduce.**

```bash
# data
~/lerobot_robot_piper/.venv/bin/python generalist/make_single_wording.py demos/generalist_v2_pi05 demos/generalist_v2_1w_pi05
# train (run 3; run 4 is the same with DATA=demos/generalist_v2_1w)
BASE=richardshkim/pi05_piper_banana_v2_full DATA=demos/generalist_v2 OUT=outputs/<name> RELATIVE=1 LORA=32 LR=1e-4 EPOCHS=2 bash scripts/finetune_job.sh
# merge
~/lerobot_robot_piper/.venv/bin/python -m real_robot.merge_lora outputs/<name>/checkpoints/015332/pretrained_model
# offline checks (add --ckpt per model)
~/lerobot_robot_piper/.venv/bin/python -m real_robot.offline_eval --dataset demos/generalist_v2_pi05 --ckpt a=<merged> --episodes 0,3,6,8,11,14,16,19,22,24,80,82,84,86,88,90,92,94,96,97,98,100,102,105,108 --out outputs/<eval>
~/lerobot_robot_piper/.venv/bin/python -m real_robot.prompt_swap_eval --dataset demos/generalist_v2_1w_pi05 --ckpt a=<merged> --episodes 0-83,86-89 --mode swap --out outputs/<swap>
~/lerobot_robot_piper/.venv/bin/python -m real_robot.prompt_swap_eval --dataset demos/generalist_v2_1w_pi05 --ckpt a=<merged> --mode novel --out outputs/<novel>
~/lerobot_robot_piper/.venv/bin/python -m real_robot.hover_replay demos/generalist_v2_pi05 --settle-deg 2
```

`--mode sibling` needs a dataset with several wordings per task (`generalist_v2_pi05`, `--episodes 0-79`).
The jobs that ran these for runs 3 and 4 are `outputs/run3_post.sh` and `outputs/run4_post.sh`.

## Where the model fits

```
voice -> Claude (Opus/Fable) -> subtask prompts -> pi0.5 on the Piper
                ^                                        |
                +--- checks scene (cameras, state) <-----+  ends at hover pose
```

- Claude turns a spoken request into an ordered list of subtasks, each one a
  prompt like those in the data ("put the duck in the bowl", "push the bowl
  forward").
- pi0.5 runs one subtask. Every demo starts and ends at the hover pose, so
  the policy reaching hover again is the handoff signal.
- Claude looks at the cameras and state: done → next subtask; failed → retry
  or re-plan.
- Built: `voice_agent/` (see its README). pi0.5 only ever sees single-step prompts. The multi-stage reasoning lives
  in Claude.

## Why LoRA, and what gets trained

- Public robot data (OXE, DROID) is from other arms. pi0.5 pads every robot's
  actions to 32 dims and has no robot ID, so other arms' joint data does not
  map onto the Piper. What transfers is the VLM's object and language
  understanding.
- So: keep the pretrained weights frozen to keep that general ability, and
  train small LoRA adapters on top. The adapters on the action expert do the
  main job: map "what to do" to the Piper's 6 joints + gripper, seen through
  our two cameras.
- Full fine-tuning does not fit the 24 GB 3090. LoRA does.

## Run 1 (started 2026-11-22 22:37)

Same recipe as the cube model in daily use
(`cube_grid_rel_lora32_2ep_20261031-1538`, checkpoint 016131):

| Setting | Value |
|---|---|
| Base | `richardshkim/pi05_piper_banana_v2_full` (community Piper pi0.5, already in Piper action space) |
| Data | `demos/generalist_v1_pi05`: all 80 episodes, 44,495 frames |
| Adapters | LoRA r32 on vision encoder, language model and action expert (attention + MLP) + projector |
| Actions | chunk-relative joints (`RELATIVE=1`, `real_robot/train_relative.py`), chunk 50 |
| Schedule | 2 epochs = 11,124 steps, batch 8, peak LR 1e-4, 100 warmup, checkpoint every 500 |
| Time | ~3.4 s/step in the first steps → ~10.5 h on the 3090 (done ~2026-11-23 09:00) |
| Output | `outputs/generalist_v1_rel_lora32_2ep_20261122-2237/` |
| Log / report | `outputs/generalist_v1_rel_lora32_2ep_20261122-2237.log`, `outputs/finetune_report.md` |

Launched with:

```bash
DATA=demos/generalist_v1 OUT=outputs/generalist_v1_rel_lora32_2ep_<ts> RELATIVE=1 LORA=32 LR=1e-4 EPOCHS=2 bash scripts/finetune_job.sh
```

Notes:
- No episodes are held out of training. Generalization is tested with the
  held-out prompts that were never recorded (below), not held-out episodes.
- The cube policy server (016131, ~7.7 GB) was left running on the GPU.
  Training shares the card with it: 21.4 of 24.5 GB used together.
- `demos/generalist_v1_pi05/.convert_done` was added by hand: the
  conversion had finished (log `outputs/convert_generalist_v1.log`), and
  without the marker `finetune_pi05.sh` deletes and reconverts.

## Run 2 (started 2026-11-23 10:32): from pi0.5 base

Same data and settings as run 1; only the starting weights differ.

| Setting | Value |
|---|---|
| Base | `outputs/pi05_base_piper`: `lerobot/pi05_base` weights (symlinked from the HF cache) with the banana checkpoint's config and processor files |
| Everything else | as run 1: LoRA r32, relative actions, LR 1e-4, 2 epochs = 11,124 steps, batch 8 |
| Time | ~3.05 s/step → ~9.5 h (done ~2026-11-23 20:05) |
| Output | `outputs/generalist_v1_frombase_rel_lora32_2ep_20261123-1032/` |

- **Question:** does starting before any Piper fine-tune keep more general ability (better held-out
  prompts), at the cost of learning the arm from 80 demos alone?
- **Lineage:** the banana checkpoint was itself fully fine-tuned from `lerobot/pi05_base` (its config's
  `pretrained_path`). So run 2 starts one step earlier on the same line.
- **Why the local copy.** `lerobot/pi05_base`'s own config declares 3 cameras (`base_0_rgb`,
  `left/right_wrist_0_rgb`) and 32-d state/action. Its processors also use two steps the installed
  LeRobot doesn't have.
  - Trying it directly failed at start: camera feature mismatch.
  - A `--rename_map` would have trained, but would have left 32-d action features against our 7-d stats.
  - The local copy has exactly run 1's features, so the merged model runs with the same flags and camera
    map, and `voice_agent` needs no change.
  - Checked before launch: loaded weights equal pi05_base's and differ from banana's. The language
    embeddings load correctly from the tied `lm_head`.
- **Merged** 2026-11-23 20:02: `checkpoints/011124/pretrained_model_merged` (log
  `outputs/merge_generalist_v1_frombase_011124.log`). That is a full checkpoint; only the adapter
  checkpoints still need `outputs/pi05_base_piper`.
- **Offline eval vs run 1** (same 10 training episodes and frames as run 1's eval, 2 seeds;
  `outputs/generalist_v1_run1_vs_run2_offline_eval/report.md`):

  | model | joints (deg) | gripper | t+50 (deg) | direction | seed spread (deg) |
  |---|---|---|---|---|---|
  | hold still | 4.20 | 0.143 | 8.22 | 0% | |
  | run 2 (011124) | **1.07** | 0.031 | 2.04 | 98% | 0.95 |
  | run 1 (011124) | 1.09 | 0.029 | 2.04 | 99% | 0.98 |
  | pi05_base (run 2 start) | 8.53 | 0.178 | 10.73 | 56% | 2.99 |
  | banana (run 1 start) | 9.24 | 0.170 | 17.28 | 59% | 4.71 |

  - A tie: both fit the training data equally. Move size ratio is 0.98-1.07 on every joint for both.
    Run 1's numbers reproduced exactly from its own eval.
  - The start points miss in opposite ways: pi05_base undershoots (moves 35-78% of the true size),
    banana overshoots (1.1-2.0x). Training removes both.
  - Training frames can't separate the two runs. Held-out prompts on the arm decide which to keep.

## Run 3 (started 2026-11-24 20:08): rounds 1 + 2, banana base

Run 1 won the live A/B (NOTEBOOK 2026-11-24), so run 3 keeps its recipe and changes only the data.

| Setting | Value |
|---|---|
| Data | `demos/generalist_v2` (merged raw) -> `demos/generalist_v2_pi05`: 110 episodes (80 round 1 + 30 round 2), 61,327 frames after idle trim, 41 prompts |
| Base | `richardshkim/pi05_piper_banana_v2_full` (as run 1) |
| Recipe | as run 1: LoRA r32, relative actions, LR 1e-4, 2 epochs = 15,332 steps, batch 8, all phrasings kept |
| Time | ~3.2 s/step -> ~13.5 h (done ~2026-11-25 09:45); 21.4 / 24.5 GB with the running server |
| Output | `outputs/generalist_v2_rel_lora32_2ep_20261124-2008/` |

- **Round 2 adds** pushes with new objects and directions, put down (from holding), place in bowl from holding, and two-step "X in the bowl and then Y on top" episodes. `demos/generalist2/plan.txt` lists all 30.
- **voice_agent needs updating once this model is in use:** new prompts, and the "never plan while holding / no put-down skill" rule is no longer true.
- **Planned next (run 4, not started):** the same 110 demos with one wording per task, to test whether phrasing variety helps or dilutes. Compare on Claude's canonical prompts, never-seen paraphrases, and held-out combos.

### Run 3 results (2026-11-26, offline)

Merged `checkpoints/015332/pretrained_model_merged` (job `outputs/run3_post.sh`; run 1 server stopped first).

- **Offline eval** (`outputs/generalist_v2_run3_vs_run1_offline_eval/`), mean joint error over the 50-step chunk:

  | episodes | run 3 | run 1 |
  |---|---|---|
  | round 1 (10 eps, both trained on) | **0.92 deg** | 1.03 deg |
  | round 2 (15 eps, only run 3 trained on) | **0.78 deg** | 5.13 deg (hold still: ~3.6) |

  No forgetting of round 1. Round 2 is training data for run 3, so it only shows the data was learned.
  Seed spread 0.82 vs 1.24 deg.
- **Prompt swap / paraphrase** (`outputs/generalist_v2_prompt_swap/`, `..._prompt_sibling/`; early frames):
  swap ratio 4.4 vs paraphrase 1.4 for run 3 (run 1: 4.6 vs 1.4). Same word reading as run 1.
  - Push direction, ratio run 3 / run 1: cube left 3.0 / 1.4, cube right 2.3 / 6.4, duck right 2.0 / 3.2,
    duck left 1.6 / 0.6, needoh right 4.9 / 1.9, needoh left 2.5 / 1.8, bowl fwd/back ~1 in both.
    Run 3's swapped-direction chunk still points along the recorded push (cos 0.85-0.97), so the
    scene still mostly decides the direction. Test left vs right from one layout on the arm.
  - pick_duck: swap ratio 2.2 = paraphrase ratio 2.2, still the weakest grounding.
- **Verdict:** run 3 is at least run 1 on round-1 tasks and also has the round-2 skills: use it as
  the generalist for the next live A/B (run 3 vs run 1 on round-1 tasks, then round-2 tasks).
- **Hover stop on round 2** (`hover_replay` on generalist_v2, `outputs/hover_replay_v2*.log`; settle 2 deg
  changes nothing): round 1 76/80 fire, round 2 11/30. Pushes end 60-83 deg off the hover (round-1
  pushes return), put-downs 15-42, stacks 29-43. No fire before 85% of any episode. So round-2 skills
  end by the step cap; voice_agent now caps push 1050, put down 900, stack 2400 steps (~1.5x the
  longest demo; live ran ~1.5x the demo median on 11-24).
- **Put-down wording** (`outputs/putdown_wording/`, run 3): "put down the orange" vs recorded "drop the
  orange" 1.2x noise; "put down the blue needoh" vs "set the needoh down on the table" 2.1x; "drop the
  orange in the bowl" 4.7x (a different task, good). voice_agent sends the recorded phrasings.
- **Round 3 recording:** end every demo back at the hover, as round 1 did. The hover stop (and the
  next subtask's start pose) depends on it, and round 2's pushes may teach run 3 to stop returning.

## Run 4 (started 2026-11-26 18:10): one wording per task

Same as run 3 except the prompts: does phrasing variety help (paraphrase robustness) or dilute
(weaker task / object grounding) when Claude always sends one phrasing?

| Setting | Value |
|---|---|
| Data | `demos/generalist_v2_1w_pi05`: `generalist_v2_pi05` hardlinked, only `meta/tasks.parquet` and the episodes' task lists rewritten. The 16 round-1 paraphrases map to the phrasing voice_agent sends (`skills.to_policy`), 41 -> 25 wordings. |
| Base / recipe | as run 3 (banana base, LoRA r32, relative, LR 1e-4, 2 epochs = 15,332 steps) |
| Time | ~3.07 s/step -> ~13 h (done ~2026-11-27 07:15); 21.4 / 24.5 GB with the run 3 server |
| Output | `outputs/generalist_v2_1w_rel_lora32_2ep_20261126-1810/` |

Compare with run 3 (offline first, then on the arm):
- **Canonical prompts** (what voice_agent sends): offline error and prompt-swap ratio. If run 4 is better
  here, variety was diluting.
- **Paraphrases:** the round-1 paraphrases are trained for run 3 but never seen by run 4. Also add
  phrasings neither model saw ("lift up the yellow duck", "move the cube into the bowl") so it is fair.
  Sibling ratio near 1 = paraphrase-robust.
- **Held-out combos** (put the orange in the bowl, pick up the needoh, ...): does either generalize better?

### Run 4 results (2026-11-28, offline)

Merged `checkpoints/015332/pretrained_model_merged` (job `outputs/run4_post.sh`, log `outputs/run4_post.log`).

| offline error (deg, 50-step chunk) | run 4 (one wording) | run 3 (all wordings) |
|---|---|---|
| Claude's wording on every episode (`..._offline_generalist_v2_1w/`), round 1 | **0.89** | 1.30 |
| recorded wordings (`..._offline_generalist_v2/`), round 1 | 1.23 | **0.92** |
| 20 round-1 paraphrase episodes, recorded wording (`..._offline_paraphrase_eps/`) | 1.30 | **0.83** |
| round 2 (identical labels for both) | 0.76 | 0.78 |

- Each model is ~0.4 deg worse on a frame whose prompt is not the one it was paired with in training.
  These are training frames, so this is mostly memorized pairing, not a verdict.
- **Task separation** (`run4_vs_run3_prompt_swap/`, Claude's wordings): swap ratio 4.1 for both.
  run 4 a bit better on pick_duck (true prompt closer 88% vs 58%) and cube right (3.4 vs 2.3), a bit
  weaker on duck pushes (1.4-1.5 vs 1.6-2.0).
- **Never-seen paraphrases** (`run4_vs_run3_novel_paraphrase/`, `outputs/novel_eval.py`; e.g. "lift up the
  yellow duck", "slide the duck left", "place the orange on the table"): ratio 1.0 for both, i.e. a new
  wording moves the chunk no more than noise. Training on 41 wordings did not make run 3 measurably more
  robust to new phrasings than run 4.
- **Answer so far:** no offline sign that variety helps or that it dilutes task grounding. Since
  voice_agent only sends one wording, run 4 matches what it will hear; the live A/B (run 4 vs run 3,
  Claude's wordings, same layouts) decides.

## After training

1. Merge adapters into a full checkpoint:
   `~/lerobot_robot_piper/.venv/bin/python -m real_robot.merge_lora outputs/<run>/checkpoints/<step>/pretrained_model`
2. Serve it on its own socket, next to the cube server (7.7 GB each, 15.8 / 24.6 GB
   together; measured 2026-11-23). Never on the default `policy.sock`: a new server
   unlinks whatever is at its path, which would cut the cube server off.

   ```bash
   make policy-server CKPT_HF=outputs/<run>/checkpoints/011124/pretrained_model_merged POLICY_SOCK=$HOME/.cache/real_robot/generalist.sock
   ```

   Config `piper_1_banana.json` (30 Hz, gripper 0..1; the Makefile's default
   `CONFIG`). `piper_1.json` fails the runner's preflight for this data. Flags
   `--base-offset-deg 90 --noise-seed 0 --end-pose-state`, cameras
   `cam_high:base,cam_wrist:wrist`. `voice_agent` defaults to all of this.
   Only one generalist server fits beside the cube server, so A/B on the arm means
   swapping run 1 and run 2 servers.
3. Stop it with `make policy-server-stop POLICY_SOCK=$HOME/.cache/real_robot/generalist.sock`.

## Pre-live checks (2026-11-23, no arm)

- **Prompt swap** (`real_robot/prompt_swap_eval.py`, `outputs/generalist_v1_prompt_swap/report.md`).
  Early frames (2/15/30% into each of the 80 episodes), true vs changed prompt, same noise.
  Paraphrase control: `--mode sibling` (`outputs/generalist_v1_prompt_sibling/`), another
  trained phrasing of the same task (ratio ~1 = treated alike):

  | early frames, 2 seeds | noise (deg) | swap: other task / object (ratio) | paraphrase: same task (ratio) |
  |---|---|---|---|
  | run 1 | 0.89 | 4.38 (4.9) | 1.26 (1.4) |
  | run 2 | 0.89 | 3.03 (3.4) | 1.38 (1.5) |

  - Both read the words, not just memorized strings: a different task moves the chunk
    3-5x noise, a paraphrase of the same task ~1.5x. Run 1 separates tasks more
    (4.9 vs 1.4) than run 2 (3.4 vs 1.5): a small edge for run 1, not a verdict.
  - **Picks are weakly grounded.** Duck vs orange swap ratio 2.0-3.1, barely above its
    paraphrase ratio (1.5-2.6). Test "pick up X" with both objects on the table.
  - **Push direction words are weak in both.** Bowl forward/back: ratio ~1 (ignored).
    Cube left/right: run 1 only reacts on "right" frames, run 2 weakly to both.
    Mid-push frames (`..._push_mid/`) are scene-driven for both, as expected. The
    layout probably gives the direction away in the demos, so test push left vs
    right from the same layout on the arm.
  - Training frames only; the arm test decides.
- **Hover stop** (`real_robot/hover_replay.py` on the 80 demos). Demos end a median
  15 deg from the hover (up to 46; some episodes start where the last ended). The
  old 20/10/2 thresholds fired on 13 of 80. The async runner checks about every 5
  frames, so defaults are now leave 40, return 30, hold 5 (~0.8 s): fires on 76 of 80,
  all after 85% of the episode (the final lift), never mid-task; 4 time out instead.
- **Start pose:** demos start within 28 deg of the hover; after a `timeout` the arm can
  be anywhere. Snapshots now report `hover_dev_deg`, and `voice_agent --live` stops
  rather than start a subtask more than 30 deg off (`--max-start-dev`).
- **Chains start empty-handed:** every demo starts with an empty gripper, so the planner
  is told to move objects with one placement skill and use pick / take out only last.
  There is no put-down skill.
- **Limits:** the demos reach within 0.035 rad of J1's lower limit and touch J5's
  upper (1.222 vs 1.22, inside the 0.05 margin). Targets get clipped there, no abort.
  Action steps exceed `max_step_delta` on 2% of frames (J2), so a little rate-limiting lag.
- **End to end** (mock arm, dry run, run 1 server on its own socket): `voice_agent` ->
  `subtask_run` -> server works; 106 ms per chunk; the hover watcher gets 7-d state.
  Fixed on the way: `voice_agent` config default (was `piper_1.json`), socket default
  (was the cube server's), and missing `--noise-seed 0` (the server refused the run).
  Tests: `test_subtask_run` 7, `test_voice_agent` 12, all pass.

## Evaluation

Single subtasks, varied layouts, ~5 trials each:

- **Trained prompts:** one phrasing per task (10 tasks). Checks the data was learned.
- **Held-out prompts:** never recorded.
  - put the orange in the bowl
  - pick up the needoh
  - take the duck out of the bowl
  - put the cube next to the duck
  - pick up an unseen object
- **Push direction:** same layout, "left" then "right" (and bowl forward/back).
  Offline the direction words were weak (see pre-live checks).
- **Also record:** does it stop at hover, unsafe motion, wrong object picked.

Then chained runs: 2-3 subtasks from one spoken request, with Claude planning
and checking between steps.

## Decision (2026-11-24): run 1

(Superseded for new work by runs 3 and 4, which add round 2; run 1 stays the live baseline
until they are tested on the arm. See Status.)

Live blind A/B (NOTEBOOK.md 2026-11-24, `generalist/trials/ab_20261124/`): run 1 scored 6/6 (3 trained + 3 held-out), run 2 scored 1.5/7, including one safety abort. Run 1's merged checkpoint (`outputs/generalist_v1_rel_lora32_2ep_20261122-2237/checkpoints/011124/pretrained_model_merged`) is the generalist model going forward. One trial per cell: before relying on numbers, run the full evaluation below on run 1.

### To do (later): why did run 1 beat run 2?

Hypothesis (NOTEBOOK.md 2026-11-24): run 1 starts from a checkpoint that already knows the Piper. Run 2 learned the arm from 80 demos through LoRA alone. It fits the training frames just as well, but copes worse with states no demo covered.

Test offline, no arm: give both models the live states where run 2 failed and compare their chunks.
- **Trial 12** (run 2 froze after grasping the duck at 56 mm). Its `after/` snapshot is the frozen state, and `run/trajectory.npz` has the joint and gripper state. Does run 1 lift from there, or stall too?
- **Trial 13** (run 2 retreated mid-push at step ~66). Only the joint trajectory and `first_frame.npz` were saved, with no camera frames mid-run. So either re-run it with frame logging, or approximate it from the start frame plus the step-66 joint state.
- If run 1 handles those states, the arm-prior explanation holds. If it fails too, the problem is the states (gripper width, push phase), not the starting weights.
- **Gap to fix first:** the runner logs no per-step camera frames. Add frame saving to `ab_trial.py` / runner `--log-dir` before the next live session, so failures can be replayed exactly.

## Decision rules

- Trained prompts fail → data or recipe problem: more epochs, check lag-flagged episodes.
- Trained pass, held-out fail → too few objects/combos: round 2 adds new objects first.
- Held-out scores drop at later checkpoints → forgetting: try fewer steps,
  pi05_base, or mix in a DROID slice (needs custom data loading).
- Doesn't stop at hover reliably → Claude needs its own done-check from the cameras.

## Round 2 data (from the round-1 gaps)

- New objects (aim for 30-50 over time), not more demos of these five.
- Recovery demos (miss, then regrasp).
- Tablecloth and lighting changes.
