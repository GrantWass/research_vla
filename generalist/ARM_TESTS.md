# Arm test plan: run 3 vs run 4 first, then compute savings

Written 2026-11-30. Everything here was built and checked without the arm, so every claim it tests is **offline, open
loop or mock-arm only** until these runs happen. Background: `generalist/JEV.md` (results), `generalist/TRAINING.md`
(runs), `voice_agent/README.md` (agent and router).

Paths are relative to `~/research_vla` on the robot PC. Set these in the shell first:
`P=~/lerobot_robot_piper/.venv/bin/python; VA=voice_agent/.venv/bin/python`.

## Focus: the run 3 vs run 4 A/B first (done 2026-12-01: tie, both far below run 1; next is a run 1 control, see TRAINING.md Status)

The first session is **one blind A/B: run 3 vs run 4** (test 1 below). It is the one open model decision: does
training on one wording per task (run 4) beat 41 wordings (run 3), given that voice_agent only ever sends one wording?
Offline couldn't tell. Do bring-up (0), then test 1, and stop there unless there is time left.

Everything else (router, call skipping, denoising steps, partial calls) is under "Later", in the order to run it.

| # | test | what it decides | about |
|---|---|---|---|
| 0 | bring-up and dry runs | the rig and the code are safe to move | 15 min |
| **1** | **A/B run 3 vs run 4** | **which model voice_agent deploys** | **45-60 min** |
| later 1 | router smoke test | voice_agent runs trained skills without Claude | 15 min |
| later 2 | shadow skip run | whether the skip judge's signal holds in closed loop (no behaviour change) | 30-40 min |
| later 3 | A/B 10 vs 3 denoising steps | whether 3 steps (-21% per call) is as good | 45-60 min |
| later 4 | A/B full vs partial calls | whether partial calls (~half the GPU) are as good; needs later 2 and 3 | 45-60 min |
| later 5 | plain skip (`--act`) | only if partial calls fail | 30 min |

## Rules for every session
- Home the arm before every trial. Nothing moves without the owner present and saying go.
- Config `real_robot/configs/piper_1_banana.json` (30 Hz, gripper 0..1). `piper_1.json` caused the "looks at the
  ceiling" runs.
- **GPU budget:** at most **two** compiled pi0.5 servers at once (about 8 GB each on the 24 GB 3090). The run 3 server
  on `~/.cache/real_robot/generalist.sock` counts as one. Check with `nvidia-smi` before starting another, and stop
  servers that aren't needed:
  `make policy-server-stop POLICY_SOCK=<sock>`.
- The PC is shared: don't kill processes that aren't ours, and commit only our own paths.
- **Grading in A/B sessions:** success / partial / fail / unsafe. **Any unsafe result is a veto for that arm,
  whatever the score.**
- With 8 pairs, only large differences show. Treat each A/B as a screen: a tie means "no evidence of harm", not
  "proven equal".

## 0. Bring-up and dry runs
1. CAN: the adapters are named `can_piper1` / `can_piper2` (udev, `/etc/udev/rules.d/80-piper-can.rules`) and
   `piper-can-up.service` brings them up when plugged in. Check with `ip -br link | grep can_piper`. Only if one is
   there but down or hung (needs sudo):
   ```bash
   sudo ip link set can_piper1 down && sudo ip link set can_piper1 type can bitrate 1000000 && sudo ip link set can_piper1 up
   ```
2. Read-only snapshot: cameras, joints, distance from the hover pose.
   ```bash
   $P -m real_robot.snapshot --config real_robot/configs/piper_1_banana.json --out /tmp/snap0
   ```
3. The run 3 server is up: `ls ~/.cache/real_robot/generalist.sock`. If not:
   ```bash
   $P -m real_robot.lerobot_policy --lerobot outputs/generalist_v2_rel_lora32_2ep_20261124-2008/checkpoints/015332/pretrained_model_merged \
     --base-offset-deg 90 --noise-seed 0 --compile reduce-overhead --socket ~/.cache/real_robot/generalist.sock
   ```
4. Unit tests (all should pass):
   ```bash
   $VA -m unittest discover -s tests -p "test_voice_*.py"
   .venv/bin/python -m unittest discover -s tests -p "test_subtask_run.py"
   .venv/bin/python -m unittest discover -s tests -p "test_skip_proxy.py"
   ```

## 1. A/B run 3 vs run 4 (main test)
**Question:** does one wording per task (run 4) beat 41 wordings (run 3) when voice_agent sends its single wording?
Offline couldn't tell: each model fits its own training wording best, both separate tasks equally (prompt-swap ratio
4.1), and both treat unseen paraphrases like the trained one.

**Arms** (labels A/B are hidden until `reveal`):
- **run3** (`outputs/generalist_v2_rel_lora32_2ep_20261124-2008`): rounds 1+2 demos, 41 wordings. It is already served
  on `generalist.sock`.
- **run4** (`outputs/generalist_v2_1w_rel_lora32_2ep_20261126-1810`): the same demos with one wording per task.

Both arms: banana base, LoRA r32, 2 epochs, 10 denoising steps, noise seed 0, the same runner settings as voice_agent.

```bash
# second server: run 4 (the run 3 server is the other arm)
$P -m real_robot.lerobot_policy --lerobot outputs/generalist_v2_1w_rel_lora32_2ep_20261126-1810/checkpoints/015332/pretrained_model_merged \
  --base-offset-deg 90 --noise-seed 0 --compile reduce-overhead --socket ~/.cache/real_robot/gen_run4.sock
$P generalist/ab_trial.py init ab_run3_run4_<date> --arms run3_run4
$P generalist/ab_trial.py next ab_run3_run4_<date>     # what to set up
$P generalist/ab_trial.py run ab_run3_run4_<date> --dry   # the first time, then without --dry
$P generalist/ab_trial.py grade ab_run3_run4_<date> <id> success|partial|fail|unsafe "note"
$P generalist/ab_trial.py reveal ab_run3_run4_<date>   # only after every trial is graded
```

- **Prompts** (8 pairs; the later A/Bs reuse them): put the duck in the bowl; pick up the yellow duck with the orange
  beside it; take the orange out of the bowl; push the cube left; push the cube right **from the same layout**; push
  the duck left; the duck + needoh stack; and held-out "put the orange in the bowl".
- **Step caps** follow voice_agent: push 1,050, stack 2,400, otherwise 900.
- **Weak spots to note:** whether push left and push right differ from the same layout, and whether the duck pick
  takes the orange instead.
- **Per trial:** run `next` and set the scene it describes. The first trial of a pair sets the layout; the second
  restores it from the before photo. Grade right after each trial, before the next one.
- **Decision:** deploy the winner in voice_agent. On a tie, keep run 4 (voice_agent sends one wording anyway).

## Later (after the A/B)

### Later 1. Router smoke test (no Claude)
**Question:** does `--brain router` send the right trained prompt, and does the arm run it the same way as with
Claude planning?

1. Dry run first (the arm doesn't move). Check that the printed "router: ... -> [...]" line is what you meant:
   ```bash
   $VA -m voice_agent.agent --brain router --router-fallback none \
     --ckpt outputs/generalist_v2_rel_lora32_2ep_20261124-2008/checkpoints/015332/pretrained_model_merged \
     --text "grab the rubber duck"
   ```
2. Live: add `--live`. Leave out `--text` to type commands one after another. Suggested commands:

   | say | should map to |
   |---|---|
   | "pick up the duck carefully" | pick up the duck (ignored: carefully) |
   | "next to the orange, put the needoh" | put the blue needoh next to the orange |
   | "push the cube to the left" | push the rubik's cube left |
   | "pick up the orange then put it down" | pick up the orange, then put down the orange |
   | "stack the needoh on the duck in the bowl" | put the duck in the bowl and then put the blue needoh on top of it |
   | "push the duck away from me" | not routed: asks to rephrase (with `--router-fallback none`) |

3. **Record:** any wrong mapping (that's a router bug: add it to `tests/test_voice_router.py`), and whether the
   hover-based check called success right. With no Claude, a missed grasp can still count as done if the arm
   returned to hover.
4. With voice: add `--voice`. Whisper mistakes also go through the router, so note any mishearing that routed to the
   wrong skill.


### Later 2. Shadow skip run (no behaviour change)
**Question:** does the skip judge's signal mean the same thing live as offline? It also records labelled data for a
camera-based judge.

Offline, the plan-tracking rule (is the arm where the last chunk said it would be, and is no gripper move coming)
skips about 30% of calls at `kmax 1` with 76-96% of skips within 0.02 rad of a fresh call. The open question: live,
"plan error" measures how well the arm tracks its command, which may be small all the time. If so, the rule reduces
to the gripper gate plus the age cap.

1. Start the proxy in front of the run 3 server. It forwards everything, so the arm runs exactly as usual. It logs
   what it *would* have skipped, plus DINOv2 embeddings of each call's images:
   ```bash
   $P -m real_robot.skip_proxy --upstream ~/.cache/real_robot/generalist.sock \
     --socket ~/.cache/real_robot/generalist_shadow.sock --log outputs/gen_jev/shadow_live.jsonl
   ```
2. Run voice_agent through it. Aim for **20 or more subtasks** covering every skill: picks, in-bowl, take-out,
   next-to, both push directions, a stack.
   ```bash
   $VA -m voice_agent.agent --brain router --router-fallback none --live \
     --policy-server ~/.cache/real_robot/generalist_shadow.sock \
     --ckpt outputs/generalist_v2_rel_lora32_2ep_20261124-2008/checkpoints/015332/pretrained_model_merged
   ```
3. Afterwards:
   ```bash
   $P -m real_robot.skip_proxy --report --log outputs/gen_jev/shadow_live.jsonl
   ```

**What to look for:**

| number | offline / replay | good sign live | bad sign |
|---|---|---|---|
| would_skip | 28-33% | 20-40% | ~50% (the plan rule never says no) or ~0% |
| skip_precision (dev < 0.02) | 76-96% | above 80% | below 60% |
| dev_when_skip vs dev_when_call | 0.008-0.013 vs 0.017-0.025 | skip clearly lower | about equal (the rule isn't informative) |
| grip_conflicts_when_skip | 0-2 | 0-2 | more than 5 |
| spread of `plan_err` in the log | 0.016-0.037 (offline q0.2-q0.5) | similar | almost all below 0.005 (the arm tracks perfectly, so plan error carries no information) |

- Also check `start_vs_state`: it should be small, under about 0.03. If it's large, the proxy's chunk frame doesn't
  match the arm's.
- The proxy's own timing adds about 15-25 ms of DINOv2 after each reply. If `infer_ms` in the runner summary
  rises a lot against a run without the proxy, rerun with `--no-embed` and say so.
- **Bring back:** `outputs/gen_jev/shadow_live.jsonl` and the `shadow_live_emb_*.npz` files. They are the closed-loop
  training set for the camera judge (next step offline).


### Later 3. A/B 10 vs 3 denoising steps
**Question:** is 3 steps as good on the arm?
- **Offline:** same error (0.0644 vs 0.0656), closes the gripper on time more often (78% vs 66%), and isn't damped
  (joint speed 3.17 vs 3.09 mrad/step; demo 3.07).
- **Compiled:** 88 vs 112 ms per call.
- **Don't try 1 step:** it overshoots (+40% speed).

```bash
# stop the run 4 server first (GPU budget)
$P -m real_robot.lerobot_policy --lerobot outputs/generalist_v2_rel_lora32_2ep_20261124-2008/checkpoints/015332/pretrained_model_merged \
  --base-offset-deg 90 --noise-seed 0 --compile reduce-overhead --denoise-steps 3 --socket ~/.cache/real_robot/gen_steps3.sock
$P generalist/ab_trial.py init ab_steps_<date> --arms steps
```
Then next / run / grade / reveal as in test 1.

**Grade more than success.** Note in the grade's note field:
- approach speed (slower than usual?);
- hesitation (hovering, small back-and-forth);
- whether the gripper closes decisively.

Fewer steps make samples less varied, which is the averaging risk. If 3 steps hovers more, that's a fail for 3
steps even if the task eventually finishes.

**Decision:** if 3 steps ties with no unsafe result and no extra hesitation, make `--denoise-steps 3` the generalist
server default (TRAINING.md "Serving"). It needs no new code.


### Later 4. A/B full vs partial calls (owner's OK)
**Question:** do partial calls hold up on the arm?
- **What a partial call is:** the cached VLM prefix plus a fresh 3-step denoise, re-anchored to the arm's state. The
  judge from later 2 picks which calls are partial.
- **Offline:** 0.0688 against fresh 0.0656 against plain reuse 0.0800.
- **Mock arm:** partial calls 14 ms against full 105 ms, about half the GPU time per call overall.
- **Run only after later 2** (the judge's signal holds) **and later 3** (3 steps is fine).

```bash
# arm "full3" = the 3-step server from later 3 (gen_steps3.sock). Arm "partial3":
make policy-server-stop POLICY_SOCK=$HOME/.cache/real_robot/generalist.sock   # GPU budget: free the 10-step server
$P -m real_robot.partial_policy --lerobot outputs/generalist_v2_rel_lora32_2ep_20261124-2008/checkpoints/015332/pretrained_model_merged \
  --base-offset-deg 90 --noise-seed 0 --denoise-steps 3 --socket ~/.cache/real_robot/gen_partial.sock   # ~77 s first compile
$P -m real_robot.skip_proxy --partial --upstream ~/.cache/real_robot/gen_partial.sock \
  --socket ~/.cache/real_robot/gen_partial_proxy.sock --log outputs/gen_jev/partial_live.jsonl
$P generalist/ab_trial.py init ab_partial_<date> --arms partial
```

- Grade the same way as later 3.
- **Afterwards:** the share of partial calls and their median ms are in `partial_live.jsonl` (`"partial": true`
  rows, `call_ms`). In the mock run, half the calls were partial.
- **Watch for:** a jerk at the switch into or out of a partial chunk. The runner blends over 4 steps.
- **Decision:** if it ties, voice_agent can run through `partial_policy` + `skip_proxy --partial` by default. The next
  step is then the camera judge trained on later 2's data.
- **Restart the 10-step run 3 server afterwards** if anything else expects it (voice_agent's default socket).


### Later 5. Plain skip (`--act`), optional
Only if partial calls fail in later 4. It is the same as later 2's proxy command with `--act`: skipped calls reuse the
old chunk, with no GPU at all. Offline it costs more accuracy (reuse 0.0800 against partial 0.0688). Compare it with a
plain run 3 session on the same prompts.

## Not testable on the arm yet
- **Done detector** (`gen_jev done`): offline it fires 3-44 frames before the end on stacks and in-bowl skills, and
  misses 3 of 4 pushes. It isn't wired into voice_agent; it needs a shadow log first.
- **Camera skip judge:** waits for later 2's data.
- **Verifier / best-of-N:** closed for the generalist (no offline gain).

## After the session
1. Append results to `generalist/NOTEBOOK.md` (date, tests, scores, notes) and update `generalist/TRAINING.md`
   Status. Copy small logs to `generalist/results/`.
2. Commit only our own paths. `generalist/trials/` holds recordings (about 25 MB per session) and stays uncommitted.
3. Leave the GPU as it was found, or say in the notebook which servers are running.
