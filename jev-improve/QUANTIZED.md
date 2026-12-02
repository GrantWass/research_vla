# Idea: a small verifier recovering a heavily quantized pi0.5 (proposed 2026-11-12)

Status: **in progress (2026-11-17).** Offline sweep, packed timing and NF4 QLoRA done; live test next. Start at section 7, latest entry.

## Claim to test

A heavily quantized pi0.5 (int8 / 4-bit weights) fits much less memory but fails the task more often.
Sampling N action chunks from it and letting a ~30M-parameter verifier pick one recovers most of the
full-precision success rate. If this holds, JEV-style verification is a way to run a VLA under tight
compute and memory budgets, not only a patch for an undertrained checkpoint.

## 1. Why: the live result of 2026-11-12

Checkpoint `2ep/004033` (weak on purpose), `piper_1_clamp.json`, 1200 steps, speed 1, JEV off. Per-trial
sheet: `results/live_20261112_sampling.csv`; server change: `results/live_20261112_server.patch`
(uncommitted on HEAD `2009af7`).

| condition (cube spot B) | grasped + placed |
|---|---|
| verifier v2 picks 1 of 16 samples (scales 0.5 / 1, 3 denoise steps) | **3/3** |
| plain single sample (10 steps, `--noise-seed 0`) | 0/2, both hovered with the gripper open |

At spot A: medoid best-of-4 hovered, verifier best-of-16 missed (1 trial each).

What this does **not** show yet:

- **Too few trials:** 3/3 vs 0/2 has one-sided Fisher p = 0.1.
- **Confounded:** noise diversity, noise scale and denoise steps all changed along with the selector.
  `--noise-seed 0` reseeds every call, so the plain policy sees identical noise each chunk.
- **The verifier is unsure:** its top pick averaged p ≈ 0.09 (uniform = 0.0625). It had clear
  preferences only at a few moments (p 0.20 at the close in trial 3).
- **Training further already fixes 004033:** the same run's `016131` went 20/20. On this task the
  verifier is not a better use of compute than training. That is why the next test is a policy that
  cannot simply be trained longer: one that has to be small.

## 2. Why quantization is the better test

- **It starts from the good model.** Compress `016131` until it breaks, instead of using a checkpoint
  we stopped early. "A working policy shrunk to fit small hardware" is the real use case.
- **No verifier retraining.** The verifier was trained only on demos (`real_robot/verifier.py`), so the
  same weights apply to any policy that sees the same cameras.
- **Small overhead.** DINOv2-small (22M, frozen, shared with JEV-lite) plus the verifier head (7.4M)
  is about 1% of pi0.5 (~3B). Scoring 16 candidates takes < 1 ms; the image features take ~25 ms.
- **Cheap sampling.** N samples share one VLM prefix pass (`pi05_samples.GraphDenoiser`): best-of-16
  ran at ~230 ms per chunk live, vs 107 ms for one compiled sample.

## 3. What could make it fail

1. **Quantization may corrupt every sample.** Selection only helps if some samples are still good.
   Undertraining left good proposals (100% offline coverage of the close, VERIFIER.md §2);
   quantization error could shift all samples the same way (bias, jitter), leaving nothing to pick.
2. **Time vs memory.** 4-bit weights shrink memory. On the 3090, bitsandbytes kernels may be slower
   than our compiled bf16 path, so the 3090 can support a memory claim, not a speed claim. A speed or
   "low compute" claim needs a small device (e.g. Jetson Orin).
3. **Cheaper fixes may exist.** A short quantization-aware fine-tune (QLoRA-style) may recover the
   accuracy without any test-time sampling.

## 4. Comparisons needed

All with the same cameras, cube spots and trial count:

| arm | what it isolates |
|---|---|
| `016131` bf16, single sample | ceiling |
| quantized, single sample, fresh noise each call | the cost of quantization |
| quantized, 16 samples, random pick | sampling diversity without judgement |
| quantized, 16 samples, verifier pick | the verifier's contribution |
| quantized + short fine-tune (optional) | the obvious alternative |

The verifier earns credit only if it beats the random pick at the same settings.

## 5. Plan

Offline first, no robot (bitsandbytes 0.50.2 is already in the lerobot venv: int8 and NF4).

1. **Quantize and measure (~2-3 h).** `016131`: quantize the PaliGemma backbone to int8, then NF4;
   keep the action expert in bf16. Per level: GPU memory, latency per chunk, action error and close
   rate on the 6 held-out demos (episodes 7, 25, 35, 50, 70, 90; `pi05_samples.UNSEEN`). Find the level
   that degrades to roughly 004033's offline numbers.
2. **Coverage and selection (~1 h).** At that level: oracle best-of-16 error (are good samples still
   there?), then verifier vs random pick vs medoid with `real_robot/select_eval.py`.
3. **Live, only if step 2 shows a gap.** The table in §4 at 2-3 cube spots, 3+ trials per arm. Park
   between batches: J5 overheated after four back-to-back trials on 2026-11-12.

Success criterion for going live: the verifier beats the random pick offline on close rate when the
demo closes, without raising closes when it should not.

## 6. Tracking

Per the project rule: dated entries here as steps run, an append-only results table under `results/`
written by each eval, and per-run provenance (git commit + dirty diff hash, checkpoint, quantization
config, data split, seeds, GPU state).

## 7. Log

### 2026-11-17: offline sweep on 016131 (HEAD 2009af7 + uncommitted: pi05_samples.py --quant, select_eval.py paths + random/oracle, new quant_bench.py)

Accuracy, simulated weight quantization of the PaliGemma backbone (289 Linear layers, 2.40B of 3.62B params;
action expert and token embeddings stay bf16). 170 frames from the 6 unseen episodes, main instruction, scales
0.5+1, 16 samples each (32 candidates). Cells: action L1 to demo, then close rate when the demo closes / when it
does not (~38 close frames: differences under 0.1 are noise). Files: `outputs/verifier/quant/select_*.json`.

| level | weight rel. err | single | random | verifier | oracle |
|---|---|---|---|---|---|
| bf16 | 0 | 0.0488, 0.63/0.20 | 0.0494, 0.60/0.19 | 0.0446, 0.63/0.19 | 0.0316, 0.68/0.16 |
| int8 | 0.010 | 0.0490, 0.63/0.22 | 0.0497, 0.63/0.19 | 0.0450, 0.66/0.20 | 0.0317, 0.68/0.19 |
| NF4 | 0.094 | 0.0484, 0.53/0.09 | 0.0485, 0.47/0.09 | 0.0458, 0.53/0.09 | 0.0317, 0.47/0.06 |
| FP4 | 0.126 | 0.0511, 0.47/0.08 | 0.0507, 0.34/0.07 | 0.0481, 0.42/0.10 | 0.0338, 0.45/0.08 |
| int4 (per-row) | 0.171 | 0.0584, 0.18/0.04 | 0.0597, 0.16/0.02 | 0.0518, 0.13/0.06 | 0.0415, 0.16/0.02 |

Real packed bitsandbytes (`real_robot/quant_bench.py`; a DtypeShim reports bf16 to pi0.5's dtype checks),
RTX 3090, eager, shared prefix, 20 frames. Files: `outputs/verifier/quant/bench_*.json`.

| level | GPU after load | peak inference | 1 sample | 16 samples |
|---|---|---|---|---|
| bf16 | 7.49 GB | 7.81 GB | 374 ms | 427 ms |
| int8 | 5.11 GB | 5.52 GB | 705 ms | 761 ms |
| NF4 | 3.92 GB | 4.25 GB | 430 ms | 484 ms |

Read: NF4 cuts memory 46% with action error unchanged, but the close rate drops (~0.63 to ~0.53); int4 breaks
closing. The oracle cannot recover closes at NF4 and below either, so this is failure mode 3.1: quantization
shifts every sample toward not closing, leaving no good one to pick. The verifier lowers action error vs random
at every level (most at int4: 0.052 vs 0.060) but does not recover closes. On the 3090 bitsandbytes is slower,
not faster (NF4 +15%, int8 +89%). Not done: quantizing the embedding table (~0.5B), CUDA-graph timing of packed
weights, the QLoRA-style fine-tune comparison (section 4).

### 2026-11-17 (later): QLoRA repairs NF4; live plan; handoff

**Direction (owner, 2026-11-17):** focus on memory-constrained deployment first; speed only if memory works well.

**QLoRA run.** `real_robot/qlora_train.py` wraps `train_relative` and quantizes the backbone (simulated NF4,
same values the packed kernel dequantizes to) right after `make_policy`, before `wrap_with_peft`. Start: merged
016131. LoRA r=32 on the same targets as 016131, lr 5e-5, warmup 50, 1000 steps, batch 8, 94 training
episodes, ~3.05 s/step (51 min). Loss flat at ~0.022. Adapter: `outputs/qlora_nf4_016131_1k/checkpoints/001000/pretrained_model`.
Launcher: `QUANT=nf4 outputs/verifier/quant/qlora.sh <out_dir>` (QUANT=none = matched control).
Eval: `pi05_samples --quant nf4 --adapter <adapter dir>` (adapters unmerged on the NF4 base, as deployed).

Same 170 frames / settings as the table above (cells: action L1, close when demo closes / when it does not):

| model | single | random | verifier | oracle |
|---|---|---|---|---|
| bf16 016131 | 0.0488, 0.63/0.20 | 0.0494, 0.60/0.19 | 0.0446, 0.63/0.19 | 0.0316, 0.68/0.16 |
| NF4 | 0.0484, 0.53/0.09 | 0.0485, 0.47/0.09 | 0.0458, 0.53/0.09 | 0.0317, 0.47/0.06 |
| NF4 + QLoRA 1k | 0.0498, 0.66/0.20 | 0.0490, 0.50/0.18 | 0.0454, 0.60/0.17 | 0.0308, 0.60/0.20 |

Read: QLoRA restores the single-sample close rate to bf16 (0.66 vs 0.63) at ~4.1-4.3 GB (adapters ~0.1 GB).
Verifier on top: lowest action error, closes 0.60 vs random 0.50 (at the noise edge: ~38 close frames).

**Pending when this was written:** matched control (same 1000 LoRA steps on bf16 016131) training via
`outputs/verifier/quant/chain.sh` (log `outputs/qlora_none_016131_1k.log`, then eval `select_none_lora1k.json`;
`outputs/verifier/quant/CHAIN` says DONE when finished). Read it with:
`cd outputs/verifier/quant && python3 summ.py none nf4 nf4_qlora1k none_lora1k` (summ.py is in that folder;
it prints the table above). If the control also improves closes, part of QLoRA's gain is just more training.

**Why the packed model was slower (for the record).** bitsandbytes dequantizes weights to bf16 before each
matmul; pi0.5's quantized part (the prefix pass, ~800 tokens) is compute-bound and runs once per call (the
10 denoise steps use the bf16 expert + cached KV); reading 7.5 GB at 936 GB/s is only ~8 ms of 374 ms. int8 is
worse (LLM.int8 outlier split). Fixes if speed matters later: fused dequant kernels (Marlin / torchao int4)
recover bf16 speed only; real speedup needs int8 activations too (torchao int8 dynamic + torch.compile, or
TensorRT). torchao is not installed; do not pip into the shared lerobot venv, use an overlay.

**Next steps, in order.**
1. Read the control result (above) and add a row here.
2. Live server support: `real_robot/lerobot_policy.py` has `--verifier` / `--noise-scales` but no `--quant` /
   `--adapter`. Add both (reuse `pi05_samples.quantize_backbone` and the PeftModel load from `Sampler`),
   check offline that it loads and matches `pi05_samples` output, and check it still works with the CUDA-graph
   path (`GraphDenoiser`). Do this before going to the arm.
3. Live test (owner at the arm), arms interleaved, 2-3 cube spots, >= 5 trials per arm per spot, home before
   every trial, park between batches (J5 overheat):
   1. bf16 016131 single (ceiling, few trials)
   2. NF4 single (cost of shrinking)
   3. NF4 + QLoRA single (does the fine-tune repair it)
   4. NF4 + QLoRA, verifier best-of-16 (does the verifier add)
   5. NF4 + QLoRA, random best-of-16 (optional; separates verifier from sampling)
   6. bf16 + 1k LoRA control (only if the control improved offline)
   Record grasped / placed / released per trial.
4. Memory, offline: quantize the token-embedding table (~0.5B params, ~1 GB bf16; only looks up instruction
   tokens), then try the action expert (~0.3B; riskier). Target: whole policy ~3 GB. Then measure peak GPU
   memory of the full stack (quantized pi0.5 + adapters + verifier + JEV-lite, ~60 MB for the last two).
5. Fewer parameters (next experiment after the quantization track): drop layers from 016131 (18 -> 12) and
   fine-tune to recover. The action expert attends to the backbone layer by layer, so drop the same layers from
   both towers. Unlike quantization this also cuts compute. Alternatives: distill 016131 into a smaller
   student; or fine-tune SmolVLA (~0.45B) on the same demos as an outside small-model baseline. The verifier
   needs no retraining for any of these.

**State of the checkout (nothing committed).** Own changes: `real_robot/pi05_samples.py` (`quantize_backbone`,
`--quant`, `--adapter`), `real_robot/select_eval.py` (argv paths, random + oracle rows, scale filter), new
`real_robot/quant_bench.py`, new `real_robot/qlora_train.py`, this file. Other uncommitted files in the tree
are not ours (Sabrina's work): commit only these paths. Results: `outputs/verifier/quant/`. Sabrina's
policy server (PID 724956, 016131 on `policy.sock`) and our 004033 server were stopped on 2026-11-17 to free
the GPU; restart them if needed.

### 2026-11-17 (evening): control read, live server support, live series started

**Control (step 1).** bf16 016131 + the same 1k LoRA steps (`select_none_lora1k.json`): single 0.0491, 0.63/0.21;
random 0.60/0.19; verifier 0.68/0.19; oracle 0.68/0.20. Single-sample closes unchanged (0.63), so QLoRA's NF4
gain (0.53 -> 0.66) is repair, not extra training. Live arm 6 dropped.

**Server (step 2).** `real_robot/lerobot_policy.py`: `--quant`, `--adapter` (quantize, then the unmerged LoRA,
before compile / graph capture), `--pick random` (ablation; logged with `--pick-log`). `pi05_samples.Sampler`
now loads through the same path. Makefile `policy-server` takes `QUANT= ADAPTER= VERIFIER= PICK= SCALES=
PICK_LOG=`. Quantization is simulated (bf16 storage): live behaviour is exact, memory is not reduced live.
The offline graph-vs-eager check was skipped at the owner's call; the server warm-up is the load test.

**Live protocol (step 3).** Switch arms with `outputs/verifier/quant/live_arm.sh N` (1 bf16 single, 2 NF4
single, 3 NF4+QLoRA single, 4 + verifier v2 best-of-16, 5 + random best-of-16; scales 0.5/1, 10 denoise
steps, fresh noise each call: `NOISE_SEED=` empty on server and run). Run per trial:
`python -m real_robot.arm home --arms 1`, then
`make jev-live JEV=off ATTEMPTS=1 NOISE_SEED= BEST_OF=<1|16> STEPS=1200 SPEED=1 SPEED_PCT=100 INSTR="pick up the Rubik's cube and put it in the bowl"`
(default CONFIG). Arms rotate in blocks per cube spot, order reversed at the next spot. Sheet:
`results/live_20261117_quant.csv`.

**Live result (2026-11-17, spot A, 1 trial each, owner scored):** bf16 016131 single 1/1 placed; NF4 single
1/1; NF4 + QLoRA single 1/1. Arms 4-5 (verifier / random best-of-16) not run: with plain NF4 already placing,
there is no failure for the verifier to fix here. Read: at this task and spot, NF4 weight quantization of the
backbone costs nothing visible live (the offline close-rate drop did not show up in 1 trial); n = 1 per arm, so
this rules out a large live loss, not a small one. QLoRA adapters left unmerged make the first compile ~500 s
(vs 35 s); steady-state latency is unchanged (0.2 s per call). Track closed in favour of smaller models
(step 5): owner wants work that can show a tangible gain.

**2026-11-18:** matched control finished: bf16 016131 + 1k LoRA single 0.0491, 0.63/0.21; verifier 0.0451, 0.68/0.19; oracle 0.0318, 0.68/0.20. Unchanged from 016131, so the QLoRA gain is adaptation to NF4, not extra training. The direction continues in SMALLER.md (fewer layers, SmolVLA).
