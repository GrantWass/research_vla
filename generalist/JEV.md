# JEV-style verifier and call skipping on the generalist (2026-11-29/30)

**All results here are offline and open loop:** the frames follow the demo, not the policy. Nothing was run on the arm.
Code: `real_robot/gen_jev.py`. Jobs: `generalist/gen_jev_post.sh`, `generalist/judge_post.sh`. Results: `generalist/results/`.

## Setup
- **Run 5** (`outputs/generalist_v2_1w_heldout_rel_lora32_2ep_20261129-2258`, step 012656, merged) uses run 4's recipe
  but holds out 18 whole episodes (`generalist/heldout.json`): one per task with 3 or more demos, plus 2 more. It is for
  evaluation only; deploy run 3 or 4.
- **Calls:** one every 6 frames on the held-out episodes, 1,643 calls in all. Each call draws 16 noises at scale 1 and
  16 at scale 0.5 with 10 denoising steps, plus the scale-1 noises again at 3 steps.
- **Error:** joint RMSE to the demo chunk.
- **Selection** uses the first 15 steps. Bootstrap intervals resample whole episodes.

## 1. Denoising steps: 3 is as good as 10
| | single-sample error | closes when the demo closes | false close | time for 16 samples (uncompiled) |
|---|---|---|---|---|
| 10 steps | 0.0658 | 0.66 | 0.16 | 425 ms |
| 3 steps | 0.0646 | 0.78 | 0.18 | 194 ms |

The compiled live server measured 82 ms against 107 ms per call (jev-improve/STATE.md). This is the easiest saving.

## 2. Verifier (choose 1 of N): no gain on the generalist
- **v4:** DINOv2 grid features, the task (id and bag of words), and a chunk from the nearest-state frame of another
  task as the hard negative. Trained on demos only.
- **Held-out demo check** (`demo_eval*.json`): ranks the demo above the other tasks' chunks on 55% of frames. Blind to
  the task it scores 54%, and the version trained without the task 54%. **The head ignores the instruction.**
- **v5** (task-swap margin loss): 50%, worse. It memorises the training episodes.
- **Best of 16 on run 5's samples** (`select_run5.json`):

  | selector | error |
  |---|---|
  | single sample | 0.0658 |
  | v4 | 0.0643 (CI -0.004..+0.002, better on 10/18 episodes) |
  | medoid | 0.0649 |
  | oracle | 0.0466 |

  The good candidates exist; picking them is the problem, as on the cube.

## 3. Call skipping: carries over to the generalist
`skip_run5_c10.json`, `skip_run5_c3.json`, `judge_run5*.json`. Never skipping gives error 0.0313 over a 6-step window.

| judge | skipped | error | gripper conflicts |
|---|---|---|---|
| plan-tracking rule (no camera) | 25% / 41% / 48% | 0.0329 / 0.0361 / 0.0380 | 12 / 15 / 18 |
| logistic regression on cheap signals + gripper gate (leave one episode out) | 22% / 36% | 0.0324 / 0.0347 | 6 / 10 |
| **JEV-like MLP classifier** (task words + cheap signals, trained on 24 run-5 training episodes), p>0.9 / 0.8 / 0.7 | 30% / 41% / 49% | 0.0343 / 0.0367 / 0.0386 | 16 / 14 / 20 |
| same MLP + 16 image PCs | 35% / 45% | 0.0357 / 0.0383 | 16 / 20 |
| same MLP + full DINOv2 grid | 60%+ at every threshold | >=0.046 | >=23 (AUC 0.63, overfits) |
| random | 26% / 39% / 47% | 0.0353 / 0.0381 / 0.0409 | 27 / 40 / 55 |
| every other call | 50% | 0.0376 | 36 |

- At 3 steps the curves are the same.
- The camera adds nothing offline. That is expected: the frames follow the demo, so the image never shows the policy
  drifting. A camera judge can only prove itself in closed loop.
- AUC for "old chunk within 0.02 rad of a fresh call": plan-tracking error alone 0.91, the scalar MLP 0.91.

## Compute
- 3 steps and about 25% of calls skipped: roughly 0.77 x 0.75 = 0.58 of the current GPU time per second of control,
  for about 5% more offline error.
- At about 40% skipped: roughly 0.46 of the GPU time, for about 15% more error.

## Next
1. **Live shadow run** (owner present): the judge logs skip/no-skip decisions while every call still runs, so the
   open-loop "plan" signal is checked against real tracking error.
2. **Live A/B** at 3 steps against 10 on voice_agent tasks. 3 steps needs no judge at all.
3. **Done detector** (subtask finished, so stop calling): pushes and stacks currently run to their step caps.
4. **Verifier:** it needs training signal that depends on the instruction, for example policy samples under swapped
   prompts, or progress toward the goal. Demos alone don't ground it.

## Live-ready pieces, without the arm (2026-11-30 afternoon)

### Shadow skip proxy (`real_robot/skip_proxy.py`)
A socket proxy between voice_agent/runner and the policy server. It forwards every message.
- **Shadow (default):** before each call it decides whether it *would* skip, using the plan-tracking rule (tol 0.0287
  rad = offline q0.4, gripper gate, at most 1 reuse). The fresh call still runs, so the log records the true label
  `dev` (old window vs fresh chunk). No behaviour change.
- **`--act`:** answers skipped calls from the old chunk. Use it only after a shadow run, with the owner at the arm.
- **Report:** `python -m real_robot.skip_proxy --report --log <jsonl>`.
- **Plumbing test with no arm** (`generalist/shadow_replay.py`): replays a recorded episode through the proxy at live
  call spacing into the compiled run 3 server. Run 3 trained on these episodes, so this checks the plumbing, not the
  accuracy.

| server | episode | would skip | skips within 0.02 rad of fresh | gripper conflicts on skips | median call |
|---|---|---|---|---|---|
| 10 steps | 74 push | 55% | 96% | 0 | 112 ms |
| 10 steps | 3 bowl | 68% | 79% | 0 | 111 ms |
| 10 steps | 103 stack | 61% | 86% | 2 | 112 ms |
| 3 steps | 74 / 3 / 103 | 54 / 65 / 65% | 96 / 85 / 86% | 0 | 88 ms |

- **Compiled, through IPC:** a 3-step call takes 88 ms against 112 ms at 10 steps (-21%).
- **Arm session, step 1:** start the proxy, point voice_agent's `--socket` at it, and run as usual.

```bash
~/lerobot_robot_piper/.venv/bin/python -m real_robot.skip_proxy --log outputs/gen_jev/shadow_live.jsonl
```

- **Step 2:** restart the server with `--denoise-steps 3` for the 3-vs-10 A/B.

### Done detector (`gen_jev done`, `results/done_eval.json`)
DINOv2 frame features + task words + elapsed time give P(the demo ends within 30 frames). It fires after 3 positives in
a row.

On held-out episodes at p>0.8 it fired on 13 of 18, a median 15 frames before the end, and never more than 90 frames
early:
- **Stacks:** 9 and 44 frames before the end. Against the 2,400-step cap that would end a stack around 1,000 steps.
- **Pushes:** missed 3 of 4. Pushes are the capped skill where it matters most.

Offline only: live, the policy may never reach the demo's final picture. Needs a shadow log before it stops anything.

### Verifier v6 (policy samples under swapped prompts): no gain
- **Data:** run 5 sampled on 46 training episodes, 8 noises under the true task and 8 under another task. Fine-tuned
  from v4.
- **Held-out best of 16:** 0.0652 against single 0.0658 (CI includes 0). Demo check 56%.
- **Why:** on its own training episodes run 5's true-prompt samples are 0.025 from the demo; held-out they are 0.066.
  That is the same train/held-out shift that closed cube v3.
- **Verifier line closed for the generalist** until there are many more held-out-style episodes, or a scorer of goal
  progress instead of demo similarity.
