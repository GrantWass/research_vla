# Closed-loop call gating for pi0.5 on LIBERO (overnight 2026-11-30 → 12-01)

Question: can a cheap JEV-like classifier cut pi0.5 compute, or raise success, **in closed loop**? Every earlier
skip/verifier result (jev-improve/SKIP.md, generalist/JEV.md on the robot PC) was open loop on demo frames.

Raw logs: `results/*.jsonl.gz` (one line per episode, per-call features and labels). All runs offline in sim; no arm.

## Setup
- Robot PC 3090 (shared; another user's 7.7 GB process was on it all night, so GPU ms are measured under contention:
  **calls × samples** is the main cost axis).
- `gs://openpi-assets/checkpoints/pi05_libero` (action horizon 10), `libero_10`, all 10 tasks.
- `server.py` — openpi policy behind a websocket, with per-request `_n` (batched noise samples) and `_steps`.
- `client.py` — LIBERO rollouts. A boundary comes every 5 executed steps; the gate decides call vs keep executing
  steps 5-9 of the old chunk. Gates: `always` (openpi default, replan 5), `never` (replan 10), `logit` (learned
  judge), `dvac` (sample-variance), `random`, `rule`, `stall` (see below).
- `queue.sh` runs arms one at a time, 5 sim workers per arm. Arms are **paired**: same task and init state indices.
- Train / eval split: the judge is fit on inits 0:20 (`trainA`), evaluated on inits 20:40.

Reproduce (robot PC):
```bash
cd ~/openpi && XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.55 .venv/bin/python ~/research_vla/libero_gate/server.py
~/research_vla/libero_gate/queue.sh   # reads ~/libero_runs/queue.txt, lines NAME|client args
~/openpi/examples/libero/.venv/bin/python ~/research_vla/libero_gate/report.py ~/libero_runs
```
LIBERO client venv: `examples/libero/README.md` "Without Docker" (uv, python 3.8). Pre-create `~/.libero/config.yaml`
or pipe `n` into the first run, or it waits on a prompt.

## Results (inits 20:40, 200 paired episodes per arm)
Cost = policy calls × noise samples per episode, relative to `always`.

| arm | success | calls/ep | samples/ep vs always | paired vs always (W/L) |
|---|---|---|---|---|
| always (replan 5, openpi default) | 0.890 | 57.2 | 1.00 | - |
| **never (replan 10)** | **0.945** | 27.4 | **0.48** | +5.5 pts (16/5) |
| never, 3 denoising steps | 0.945 | 27.4 | 0.48 (and ~0.3 of the step cost) | +5.5 (16/5) |
| random 50% skip | 0.945 | 36.2 | 0.63 | +5.5 (16/5) |
| learned judge `logit50` | 0.935 | 39.6 | 0.69 | +4.5 (17/8) |
| replan 10 except gripper toggles (`gripgate`) | 0.930 | 29.3 | 0.51 | +4.0 (17/9) |
| stall detector + best-motion-of-4 recovery | 0.930 | 29.6 | ~0.6 | +4.0 (15/7) |
| DVAC-style variance over 4 samples | 0.930 | 38.8 | 2.7 | +4.0 (14/6) |
| always, 3 denoising steps | 0.915 | 56.1 | 0.98 | +2.5 (14/9) |

**Replan-5 vs replan-10, split by when the inits were chosen.** The gap was found on inits 20:40 (0.890 vs 0.945,
16/5); inits 0:20 and 40:50 were added afterwards to confirm it. **Confirmation set alone (300 paired episodes):
0.940 vs 0.950, task-8 failures 13 vs 8. Not significant.** (inits 0:20 replan-5 is `trainA`, which drew 4 samples
per call and executed sample 0: same distribution.) So the honest headline is **replan-10 matches replan-5 at half
the calls**, with a possible edge on task 8 ("put both moka pots on the stove"). The `always` arm on 20:40 drew low,
which inflates the "paired vs always" column; gaps between gates (0.930-0.945, about 3 episodes) are noise.
Every failure in every arm is a timeout. DVAC's paper (2606.03847, Table 7, 100 episodes) reports Long fixed-5 0.92
and fixed-10 0.90.

## Findings
1. **On LIBERO, the latency win needs no classifier.** Replan 10 halves the calls and matches replan 5. Every gate
   we ran lands at or below replan 10 on success while calling more, and a random 50% gate matches the learned judge. Any gating
   paper on pi0.5/LIBERO must beat fixed replan-10, not replan-5 (DVAC's headline "baseline" is replan-5; its own Table 7 has fixed-10 too).
2. **Open-loop judge quality does not carry to closed loop.** The skip label (stale remainder within the median
   distance of a fresh chunk, no gripper conflict) was predictable at AUC 0.91 open loop on the Piper data (different robot, policy, label, and a plan-tracking
   feature that has no LIBERO equivalent, so this is suggestive, not a matched comparison); here, on
   the policy's own rollouts, the cheap judge scores 0.69 (episode-grouped CV, 10,611 boundaries), sample variance
   0.73, both 0.77. And agreeing with a fresh chunk is not what decides success: arms that skip more do as well or
   better.
3. **Fewer denoising steps is free.** 3 steps ties 10 at replan 10 (0.945 both). Replan 10 + 3 steps measured
   0.41 of the default arm's GPU time (contended; the VLM prefix dominates per-call cost, so steps alone save less).
4. **Failure prediction works; the recovery I tried does not.** A causal stall score (mean end-effector motion over the
   last 8 boundaries, scored only over still-running episodes, `stall.py`) predicts timeouts at AUC 0.72-0.85 with
   ~150-280 steps of lead; at t=250 the 10% most-stalled fail 47% vs 13% base. Recovery = call every 5 steps with 4
   samples and take the most-moving one: 6 of 20 triggered episodes succeeded. The fair base rate applies the same
   causal trigger to arms without recovery: 32 of 56 triggered episodes succeeded across never/never_a/never_b (57%;
   59% including random50 and gripgate). So the trigger flags ~40% eventual failures (vs ~5% base), and this recovery
   makes it worse (30% vs ~57%).

## What this means for the paper
- "Classifier skips calls to save latency" is not a defensible contribution on LIBERO: a fixed longer horizon is
  better and free. It might still hold on the Piper, where open-loop skip error grew with chunk age, but that needs
  the live shadow run.
- The usable piece is the **detector**, not the gate: cheap, early (hundreds of steps of lead), and calibrated on the
  policy's own rollouts. It needs a recovery that does not hurt slow-but-fine episodes, e.g. only act on high-confidence
  stalls, or hand off to a slower planner / human (the voice_agent's Claude check) instead of changing the policy.
- Methods point worth a paragraph anyway: open-loop judge metrics overstate closed-loop value (0.91 vs 0.69 AUC).
- **The `dvac` arm is not DVAC.** Real DVAC uses free single-sample variance over the final denoising steps and
  reports Long 0.97, above our replan 10. It is the one competitor not run here, and the top next experiment (needs
  intermediate x0 estimates out of `sample_actions`). If it holds, the cheap-judge story must beat it, not replan 5.
- Not tried: harder benchmarks with headroom (LIBERO-Plus perturbations, RoboTwin).


## Related work checked tonight (2026-11-30)
- **autotrust/JEV-9B** (huggingface.co/autotrust/JEV-9B): a general Qwen3.5-9B decision model with a ~40M System-1
  head, not a robot model. Its robot demo is MuJoCo only: two binary questions per step (target left/right, above/below
  the gripper), step and halve the step on a flipped answer, then grasp. Self-reported 10/20 scenes at ~165 ms per
  decision; the authors call it a visual judge, not a controller. Same picture as our JEV-9B servo.
- **"Astra" + VLA**: the robotics one is NVIDIA SRL's Astranomy (CoRL 2026 LBR): a frontier multimodal model as the
  policy on RoboLab-120; its "orchestrated" mode accepts or overrides chunks from a fast policy at ~11 s per call.
  pi0.5 is only a baseline there. Useful as the expensive-verifier contrast to a cheap judge.
- **Direct competitors on gating**: DVAC (2606.03847, denoising-variance chunk length, pi0.5 LIBERO Long 0.92 -> 0.97),
  PAV (2610.21434, verifier in pi0/pi0.5 feature space sets the horizon, no numbers in abstract), Bernoulli-Continuation
  (2608.03483). Failure detectors: FAIL-Detect, SAFE, FIPER. Survey numbers are from abstracts unless stated; JEV-9B and Astranomy details checked on their pages.

## Round 2 (2026-12-01 day): our classifier with DVAC/PAV-style mechanics
Same eval scenes (inits 20:40, 200 paired episodes). Code: `server.py` `_traj`, `client.py` gates `dvac_real`,
`probe`, `horizon:`, trainer `train_horizon.py`.

- **Real DVAC baseline** (`dvac_real`): the server reruns pi0.5's sampler as a fixed scan and returns each step's
  clean-action estimate; score = variance over the last 5 of 10 steps, summed over the 7 action dims, one sample, no
  extra cost. Execute up to the first chunk index above mu + 2 sigma of the last 5 chunks' scores (10 if none).
- **Our judge, PAV-style:** 600 `probe` episodes on training inits (0:20, 40:50, two seeds) with chunk length drawn
  uniformly from {3, 5, 10} at each call. Per call, cheap external features (stall = recent end-effector motion, image
  and wrist change since last call, gripper toggles in the next 3/5/10 steps, chunk motion). Label = the episode
  failed. One logistic model per length; the gate picks the longest length whose predicted failure is within 0.005
  of the best.
- **Leak caught:** with all calls the judge scored AUC 0.99, because every failure is a timeout and late calls exist
  only in failing episodes. Training uses calls before step 250 only, without the time feature.

| arm | success | calls/ep vs always | paired vs always (W/L) |
|---|---|---|---|
| never (replan 10) | 0.945 | 0.48 | 16/5 |
| **our outcome judge** (`horizon`) | 0.935 | 0.82 | 14/5 |
| **real DVAC** (`dvac_real`) | 0.925 | 0.62 | 12/5 |
| always (replan 5) | 0.890 | 1.00 | - |

**Why neither adaptive gate can win here:** in the probe data the failure rate does not depend on chunk length (4.1% /
4.4% / 4.4% for 3 / 5 / 10 steps, calls before step 250). Failure is predictable early (judge CV AUC 0.68 before step 250; the
gripper-toggle-soon feature is the strongest, stall second; DVAC's score is chance at 0.47-0.56), but chunk length is
not a lever that changes the outcome. So the judge's per-length risks differ only by noise. It picked 3 steps on 40%
of calls, spending 1.7x replan-10's calls for no gain. DVAC lands between replan 5 and replan 10 on calls and
does not beat replan 10 on success. Its paper's 0.97 on LIBERO Long did not reproduce here (0.925; their α=2, our
reimplementation of eq. 4; their reported fixed-10 was 0.90 vs our 0.945).

**Conclusion for the paper:** on LIBERO with pi0.5, chunk-length control (ours, DVAC, and by extension PAV) has no
headroom over fixed replan-10, because the length doesn't change who fails. A cheap external classifier *can* flag
likely failures early (AUC ~0.68 at matched time, ~0.7-0.85 for the stall score later). Its value depends on an
intervention that actually changes outcomes (retry, re-grasp, hand-off to a planner or human), not on chunk length.

## Round 3 (2026-12-01 → 12-02): weaker policies (pi0, SmolVLA) on libero_10
Question: does the classifier (verifier = pick the lowest-risk of 4 samples on flagged calls; skipper = learned skip
gate) add value when the policy is weaker and fails more? Same eval inits 20:40, paired against each model's replan-10.
- pi0: `gs://openpi-assets/checkpoints/pi0_libero`, `server.py --config pi0_libero --port 8001`.
- SmolVLA: `HuggingFaceVLA/smolvla_libero` via `smol_server.py` (lerobot 0.4.4 venv; msgpack/websockets/num2words in
  a side `--target` dir, shared venv untouched), client `--res 256`. No DVAC score (returns zeros).
- Each model gets its own classifiers: outcome judge from 300 `probe` episodes (`train_horizon.py`, threshold = 75th
  percentile of k=10 risk), skip judge from a 4-sample replan-5 run on inits 0:20 (`train_judge.py`).

| model | arm | success | replan-10 | W/L | samples vs replan-10 |
|---|---|---|---|---|---|
| pi0 | replan 5 | 0.758 | 0.863 | 12/32 | 2.22 |
| pi0 | verifier, pi0.5 judge | 0.842 | 0.863 | 12/16 | ~1.0* |
| pi0 | verifier, own judge (2 repeats) | 0.866 (0.905 / 0.826) | 0.863 | 15/7, 14/21 | ~1.0* |
| pi0 | skipper, own judge | 0.842 | 0.863 | 16/20 | 1.45 |
| SmolVLA | replan 5 | 0.380 | 0.470 | 28/46 | 2.09 |
| SmolVLA | verifier, pi0.5 judge | 0.460 | 0.470 | 36/38 | ~1.0* |
| SmolVLA | verifier, own judge | 0.435 | 0.470 | 35/42 | ~1.0* |
| SmolVLA | skipper, own judge | 0.375 | 0.470 | 27/46 | 1.68 (calls) |

\*verifier's extra samples are not in the per-call log; true cost is somewhat higher. pi0 replan-10 has 190 episodes
(one worker lost its connection). libero_90 with pi0.5 (replan 10, 176 episodes): 0.31, bimodal (57/89 tasks 0%,
22 at 100%), so no headroom for selection.

Judge quality: outcome judge CV AUC 0.73 (pi0), 0.63 (SmolVLA); skip judge 0.67 (pi0), 0.74 (SmolVLA; sample
spread 0.74/0.73). Failure rate vs chunk length in probes: pi0 15.9/15.7/15.4%, SmolVLA 60/62/61% for k=3/5/10.

**Findings.** (1) Neither classifier use beats replan-10 on any of the three policies; the verifier is within noise
(two identical pi0 runs differ by 8 points), the skipper loses success while calling more. (2) The "helps dumb models"
effect from open-loop Piper does not appear closed loop on LIBERO: choosing among samples of the same policy does not
change who fails. (3) Replan-10 beats replan-5 on every model and the gap grows as the policy weakens (+5.5 pi0.5,
+10.5 pi0, +9 SmolVLA), a cleaner finding than any gate.
