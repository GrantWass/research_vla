# Where we are: smaller VLA + verifier + skipped calls (2026-11-19)

Status: **paused until the owner's new demos on harder tasks arrive** (being recorded). This page is the
hand-off. Read it first; the details are in the files it links. Nothing here is live-tested unless it says so.
Nothing in this track is committed (section 6).

## 1. Thesis

Shrink the policy for memory first, compute second. Then show that a policy-agnostic verifier (pick the best of N
samples) and a judge that skips policy calls keep the small model's accuracy.

The paper-shaped claim to aim for: *a 6× smaller VLA plus the verifier and a call-skipping judge matches full pi0.5
on the arm, at equal or less GPU time per second of control.* Not shown yet.

## 2. What is measured

### Models

Offline, on 170 frames from the 6 episodes no model trained on (7, 25, 35, 50, 70, 90). Best-of-32 means 16 noises
at scales 0.5 and 1. Each cell is the action error (joint RMSE to the demo, first 15 steps), then the close rate
when the demo closes / when it doesn't. Latency is on the 3090, uncompiled.

| model | params | peak GPU | 1 / 16 samples | single | medoid | verifier v2 | oracle |
|---|---|---|---|---|---|---|---|
| pi0.5 016131 | 3.62B | 7.81 GB | 360 / 423 ms | 0.0488, 0.63/0.20 | 0.0462, 0.60/0.15 | **0.0446**, 0.63/0.19 | 0.0316 |
| 12 layers, adapter merged | 2.81B | 6.07 GB | 259 / 299 ms | 0.0499, 0.66/0.17 | **0.0446**, 0.45/0.13 | 0.0457, 0.60/0.17 | 0.0293 |
| NF4 + QLoRA | 3.62B, 4-bit | 4.53 GB | 728 / 741 ms | 0.0498, 0.66/0.20 | 0.0462, 0.50/0.13 | **0.0454**, 0.60/0.17 | 0.0308 |
| SmolVLA 15k | 0.45B | 1.28 GB | 325 / 479 ms | 0.0520, 0.82/0.22 | **0.0480**, 0.71/0.15 | 0.0489, 0.76/0.20 | 0.0353 |

### Live compute

The live server runs compiled pi0.5 (CUDA graphs). Per call:
- 107 ms at 10 denoising steps, 82 ms at 3;
- best-of-8 at 3 steps: 149 ms (shared prefix).

The live runner calls about every 6 control steps: ~196 calls per 40 s run, 162 ms each end to end.

### Findings

1. **Shrinking costs little offline.** Every small model is within 7% of 016131's single-sample error.
2. **The verifier helps every model.** v2 is trained on demos only, so it is policy-agnostic. It cuts single-sample
   error by 6–9% on every model, so a small model + v2 matches 016131 alone (SmolVLA 0.0489 vs 0.0488). The medoid
   (no verifier) matches it on error but closes less often (SMALLER.md section 8).
3. **A verifier trained on each model's own samples (v3) is closed.**
   - From scratch it is worse than a random pick, even on unseen training episodes.
   - Fine-tuned from v2 it gains 2–8% on validation episodes but averages zero held-out.
   - Causes: the policies are 1.5–2× more accurate on their own training episodes, and only 6 episodes are held
     out (SMALLER.md section 8, 11-18 and 11-19 entries).
4. **Skipping calls works offline** (SKIP.md):
   - A camera-free judge (is the arm where the old plan put it; does the old plan move the gripper next) skips
     ~25% of calls for ~5% more error, half the cost of random skipping, on 016131, SmolVLA and 12 layers.
   - At ~45% skipped it is no better than running every chunk twice as long (+15–25%). The JEV-lite and camera
     gates mainly cut gripper conflicts.
   - Never reuse a chunk for more than 1–2 calls.
5. **Things that don't work:**
   - Splitting compute by task phase: skipping costs most during the fast carry, and the verifier's gain isn't
     concentrated at the grasp.
   - v2 as the skip judge: chance level. Picking a candidate and deciding when to call need two models.
   - JEV-9B as a per-step judge: ~170 ms is more than the pi0.5 call it would save.
6. **SmolVLA is slower than compiled pi0.5 today.** Its ~59 ms of GPU work takes ~325 ms wall, because Python
   kernel launches dominate. A CUDA graph or torch.compile is required before any compute claim.

### Live evidence (RESULTS.md sections 7–8)

- **Weak checkpoint 004033** (lines up, then hovers): v2 best-of-16 placed 3/3 at spot B, against 0/2 for a single
  sample. This is confounded: noise scale and step count changed too, p ≈ 0.1, and there was no random-pick control.
- **016131** placed 20/20 earlier and 1/1 on 11-17, as did both NF4 versions (1/1). The verifier wasn't run: nothing
  failed.
- **12 layers and SmolVLA:** never run on the arm.

## 3. What limits every claim now

- **Too few held-out episodes.** Six give a standard error of ~0.0012 on a 0.045 error, so effects under ~5% can't
  be resolved. Most results sit near that.
- **The task is at ceiling.** The full model places 20/20 at the usual spots, so live there is nothing for the
  verifier to fix and no headroom for the small models to show a gap.
- **The metric is a proxy.** Distance to one demo's action, while several actions are valid.
- **Offline is open loop.** The frames follow the demo, not the policy. This matters most for the skip judge.

The new harder-task demos address the first two.

## 4. How the new demos get used

### Same task, harder (positions, clutter)

- **Hold out whole episodes first**, before anything trains, and record the split in a file. That is the new test
  set; aim for ≥ 20 held-out episodes.
- **Add the rest to v2's training data.** v2 learns from demos only, so more demos improve it for every model
  without the shift that killed v3.
- **Evaluate the existing policies on them as they are** (a generalisation test). Fine-tune only if they fail
  outright.
- **Live:** settings where 016131 sometimes fails give the A/B its headroom.

### A new task

- **Every policy must be fine-tuned on it first.** Recipes: 016131's LoRA run; 12 layers LoRA r=128 for 6k steps;
  SmolVLA 15k steps at ~0.8 s/step.
- **Some pieces assume cube pick-and-place:**
  - `jevlite_data.segments()`: the gripper-trace parse behind phase labels, sample-frame points and the skip
    study's phase split;
  - JEV-lite's phase head;
  - Spotter's profile;
  - v2's gripper weighting (single grasp).

  v2's candidate recipe (time shifts, hold still, noise, other episodes) is generic.

### Checklist when the demos land

1. Convert them to LeRobot format like `demos/cube_grid_all_pi05` (state, action, base and wrist cameras, 30 fps).
   Count how many `segments()` parses.
2. Fix the held-out split by episode and write it down.
3. Retrain v2 on all training demos, old and new: `verifier.py train` needs that dataset's DINOv2 grid features,
   made with the JEV-lite feature step (RUNBOOK.md).
4. Per model, re-run on the new held-out episodes:
   - `pi05_samples --episodes <held-out>`;
   - `select_eval`, which hard-codes `demos/cube_grid_all_pi05`: give it a dataset argument first;
   - `skip_eval sample --episodes <held-out>`.

## 5. The plan after the demos

1. **SmolVLA speed** (no arm): a CUDA graph or torch.compile; compiled numbers for 12 layers too. Required for a
   compute claim.
2. **One offline frontier** (no arm), on the new held-out episodes at the live call rate:
   - model: 016131, 12 layers, SmolVLA;
   - samples per call: 1, 4, 8, 16;
   - selector: single, medoid, v2;
   - skipping: none, ~25%, ~40%.

   Plot action error and gripper conflicts against measured GPU ms per second of control, with peak memory as
   marker size. That is Figure 1, and it picks the 2–3 setups worth arm time.
3. **Shadow run of the skip judge on the arm:** behaviour unchanged; it logs what would have been skipped and the
   fresh chunk there, so closed-loop error is measured. Owner present.
4. **Live A/B at matched compute**, in the harder setting, 15–20 trials each:
   - 016131, a single sample every call;
   - SmolVLA, a single sample;
   - SmolVLA + v2 + skip judge;
   - a random-pick control.
5. **If the verifier needs to be stronger:** the progress scorer (VERIFIER.md section 5). The gap to the oracle
   (0.029–0.035 vs 0.045) is the biggest accuracy headroom.

Dropped:
- NF4: SmolVLA beats it on memory and speed.
- Per-model verifiers.
- Phase-based allocation.
- JEV-9B as a per-step judge.

## 6. Where things are (robot PC, `~/research_vla`, branch `robot/jev-pipeline`)

- **Docs:** SMALLER.md section 8 (the four models, v3), SKIP.md (skip study), VERIFIER.md (v1/v2, best-of-N
  wiring), QUANTIZED.md, RESULTS.md (live).
- **Models:**
  - 016131: `outputs/cube_grid_rel_lora32_2ep_20261031-1538/checkpoints/016131/pretrained_model_merged`;
  - 12 layers: keep layers `0,1,2,4,5,7,8,10,11,13,15,17` + adapter
    `outputs/pi05_12L_016131_6k/checkpoints/006000/pretrained_model` (set `MERGE_ADAPTER=1` for speed);
  - NF4 + QLoRA: `outputs/qlora_nf4_016131_1k`;
  - SmolVLA: `outputs/smolvla_cube_15k/checkpoints/015000/pretrained_model`.
- **Verifier:** `outputs/verifier/v2`.
- **Results:** `outputs/verifier/quant/` (samples, `select_*.json`, `v3val/`) and `outputs/skip/`
  (`SUMMARY.txt`, `phase_split.json`).
- **Uncommitted code from this track:**
  - `real_robot/verifier.py`: validation split, early stopping, feature cache;
  - `pi05_samples.py`: SmolVLA, `--keep-layers`, `--quant`, `--adapter`;
  - `lerobot_policy.py`: `MERGE_ADAPTER`;
  - `relative_actions.py`: SmolVLA's state axis;
  - `select_eval.py`: `VERIFIER=`;
  - new files `quant_bench.py`, `qlora_train.py`, `skip_eval.py`.

  The tree also has uncommitted edits to `runner.py`, `jev_guard.py`, `config.py`, `piper.py`, `Makefile`, some
  of them another user's. Commit by path, hunk by hunk.
- **Disk:** 264 GB free on 11-19. It filled on 11-18 and truncated a file mid-write, so check `df` before long jobs.
- **Rules:** never move the arm without the owner; never stop another user's GPU jobs; never overwrite a doc other
  sessions edit (append or make targeted edits).
