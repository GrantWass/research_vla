# Skipping policy calls when the last chunk still holds

Status: **offline study done (2026-11-19 12:10 CST); not wired into the runner, not run on the arm.**

Question (owner, 2026-11-19): can a JEV-like judge tell the policy to carry on along its current chunk, so a
pi0.5 call can be skipped to save compute and latency?

Code: `real_robot/skip_eval.py` (sample, analyze), `outputs/skip/skip_summ.py`. Data and results:
`outputs/skip/` (`calls_<model>.npz`, `skip_<model>_k<cap>.json`, `SUMMARY.txt`). Related: Spotter
(`spotter/`), which already runs a fast judge beside every pi0.5 call but never skips one.

## 1. Where the compute goes now

The live runner (`--async --execute-steps 8`) calls pi0.5 about every 6 control steps. In the 2026-11-17
016131 run that was 196 calls in 1,200 steps (40 s) at 162 ms each end to end (107 ms of compiled GPU time).
Each chunk has 50 steps, so about 44 of them are thrown away. Async already hides the latency: the arm never
waited (`starved_steps` 0). So a skip saves GPU time; it does not make the arm react sooner.

## 2. Method (offline, open loop)

- Along the 6 held-out episodes (7, 25, 35, 50, 70, 90), one call every 6 frames with fixed noise, like
  the live `--noise-seed`. That gives 655 calls per model. Two fixed noises were used, so the sampling floor
  is measurable.
- At each call, the window a skip would execute (the same 6 steps taken from the last fresh chunk, k calls
  old) is compared with:
  - the fresh call (`dev`, joint RMSE in rad);
  - the demo (`err`);
  - the gripper: a "conflict" is a window where the gripper targets differ by more than 0.3, meaning one
    says close or open and the other doesn't.
- Judges see only signals that need no pi0.5 call. Each is capped at 1, 2 or 4 skips in a row:
  - **no camera**: is the arm where the old plan put it (joint RMSE), and does the old plan move the
    gripper in this window? About 0 ms to run.
  - **rule**: the same, plus image change since the chunk's call (DINOv2 cosine distance) and JEV-lite
    p(grasp)+p(release) < 0.5. About 10–20 ms, which is ~free when Spotter runs (it already encodes every
    ~8 steps).
  - **learned**: logistic regression on those signals, predicting "old chunk within ε of fresh", leave one
    episode out. **+gate** adds the gripper and phase gates.
- Baselines:
  - **fixed**: run each chunk 12, 18, … steps, with no judge.
  - **random**: skip with probability q.
  - **oracle**: skip while `dev` < ε. This needs the call, so it is an upper bound.

## 3. Results

Never skipping, the error is 0.0218–0.0223 rad per step. Two noise draws at the same frame differ by
0.010–0.012 rad. Each call a chunk is reused makes its window worse, roughly linearly (016131):
- `dev`: 0.018 → 0.031 → 0.041 → 0.049 rad;
- `err`: 0.033 → 0.043 → 0.051 → 0.057 rad.

So never let a chunk run more than 1–2 calls past its own.

Cap of 2 skips in a row. Cells are the error added vs calling every time, and gripper conflicts in 655 windows:

| about 25% of calls skipped | cost to run | pi0.5 016131 | SmolVLA | 12 layers |
|---|---|---|---|---|
| oracle (needs the call) | – | +3%, 6 | – | +3%, 4 |
| no camera: arm vs old plan, no planned gripper move | ~0 ms | +5%, 7 | +8%, 5 | +5%, 3 |
| rule: + image change + JEV-lite grasp/release gate | ~10–20 ms | +6%, 4 | +7%, 0 | +6%, 0 |
| learned + gate | ~10–20 ms | +9%, 4 | +8%, 1 | +6%, 0 |
| random | 0 | +13%, 5 | +15%, 6 | +10%, 1 |

| about 45% of calls skipped | pi0.5 016131 | SmolVLA | 12 layers |
|---|---|---|---|
| oracle | +13%, 10 | +12%, 10 | +13%, 8 |
| no camera | +18%, 6 | +21%, 2 | +16%, 5 |
| learned + gate | +22%, 5 | +23%, 0 | +23%, 2 |
| rule | +24%, 5 | +27%, 0 | +21%, 1 |
| fixed: every chunk runs 12 steps | +25%, 8 | +29%, 9 | +22%, 4 |
| random | +26%, 10 | +33%, 11 | +24%, 6 |

Full tables, all caps and settings: `outputs/skip/SUMMARY.txt`. The best setting per band was picked on the
same data. That is mildly optimistic for every method with several settings, including random.

Reading:
- **A quarter of calls can go for about 5% more error.** In absolute terms that is ~0.001 rad (0.06°) per step:
  the executed actions change by a quarter of what a different noise draw changes them. A judge halves the cost
  of skipping vs skipping at random, on all three models.
- **About half the calls can go for 15–25% more error**, close to what simply running every chunk twice as long
  costs. At that rate a judge buys little error, but its gates keep the gripper safe: 0–5 conflicts vs 4–11.
- **The cheapest judge is about as good as any.** It checks whether the arm is where the old plan put it and
  whether the old plan moves the gripper next, with no image. The camera and JEV-lite gates mainly cut gripper
  conflicts.
- **The small models skip the same way.** SmolVLA and 12 layers behave like 016131.
- **JEV-9B is the wrong size for this.** At ~170 ms per question it costs more than the 107–160 ms call it would
  save. The judge must be far cheaper than the policy: joint arithmetic, or Spotter's DINOv2 heads.

## 4. What this can't tell yet

- **Open loop.** Here the arm follows the demo, so "arm vs old plan" measures how far the demo left the plan,
  which is roughly what a fresh call corrects. Live, the arm follows the old plan, and that signal becomes
  tracking error. Live tracking error is on the same scale (median 0.002–0.016 rad, p80 0.007–0.024 over ten
  live runs on 11-12 and 11-17), but it is a different quantity. Whether the camera-free judge holds up live,
  and whether stale chunks compound or self-correct in closed loop, needs the arm.
- **Error vs one demo is a proxy** for success. The gripper-conflict count is the safety proxy.

## 5. How it would run, and why it matters for the thesis

- **Runner.** A `should_call()` hook in `runner._async_loop`, just before it launches the next inference. If the
  judge says carry on, extend the current chunk by one stride (cap 2 skips, i.e. at most 18 of its 50 steps)
  instead of calling. Not written yet: `runner.py` is shared, and the change waits for the owner's go-ahead.
- **Compute.** At ~25% skipped, a run makes ~50 fewer calls (~8 s of server time per 40 s run). At ~40%, ~80
  fewer (~13 s).
- **Latency.** No gain while async keeps up. The gain is where a call is slower than the execution window:
  - sync control;
  - weaker hardware;
  - an expensive call at the moments that matter: best-of-8 with the verifier is 149 ms compiled at 3 denoising steps vs 107 ms
    single (VERIFIER.md).
- **Thesis link.** Skip in free space and spend the saved compute on best-of-N + verifier at grasp and
  release. At 40% skipped, best-of-8 on every remaining call averages 0.6 × 149 ≈ 89 ms per decision, under
  today's 107 ms for a single sample every call. That is a compute-neutral way to test "the verifier helps a
  smaller model under a budget" on the arm.

## 6. Next

1. Shadow on the arm (no behaviour change): log what the camera-free judge and the rule would have skipped,
   plus the fresh chunk at those calls, so closed-loop `dev` is measured. Needs the owner present.
2. Live A/B, ~10 trials each: call every time vs judge at ~25% skipped. Then skip + best-of-8 + verifier at the
   remaining calls vs single sample every call.
3. Try it with SmolVLA, where the saved compute matters most (its best-of-16 is 479 ms, SMALLER.md).

## 7. Two follow-up checks (2026-11-19 13:00 CST)

- **By phase** (`outputs/skip/phase_split.py`, `phase_split.json`; phases from the demo gripper trace):
  - Skipping costs most in the carry: +84–94% error for a chunk one call old, during fast motion. It costs least
    near the grasp and release (+35–72%).
  - The verifier's best-of-32 gain is spread across phases: carry −8 to −12%; near the grasp −12% for 016131
    but +1% and −3% for 12 layers and SmolVLA. Cells hold 15–40 frames.
  - So "skip in free space, verify at the grasp" by phase is not supported. Allocate per moment, not per phase.
- **The v2 verifier is not a skip judge** (`outputs/skip/ver_skip_auc.py`):
  - Its score of the old chunk ranks "safe to skip" at AUC 0.41–0.55, which is chance. Its scores only compare
    candidates at the same frame.
  - For comparison, image change scores 0.64–0.72 and plan deviation 0.90–0.96 (open loop, section 4).
  - Choosing a candidate and deciding when to call are two jobs for two models.
