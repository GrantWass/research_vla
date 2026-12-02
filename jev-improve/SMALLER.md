# Plan: a layer-dropped pi0.5 (proposed 2026-11-17)

Status: **four models scored offline; per-model verifier v3 negative, also with an episode validation split (2026-11-19 10:30 CST). See the end of section 8.**
(QUANTIZED.md), where NF4 cut memory with no visible live cost but did not make inference faster.

## 1. Goal

A smaller, faster pi0.5 that still places the cube live. Drop 6 of the 18 transformer layers from 016131
(`outputs/cube_grid_rel_lora32_2ep_20261031-1538/checkpoints/016131/pretrained_model_merged`), fine-tune to
recover, and compare to 016131 on accuracy, latency and memory. Unlike quantization, this cuts compute too,
and it stacks with NF4.

Estimated size (to be measured, not assumed):

| part | per layer | 18 layers | after dropping 6 |
|---|---|---|---|
| Gemma-2B backbone (width 2048, MLP 16384) | ~110M | ~1.98B | ~1.32B |
| action expert (width 1024, MLP 4096) | ~17M | ~0.31B | ~0.21B |
| whole policy (+ SigLIP ~0.4B, embeddings ~0.53B) | | 3.62B | **~2.86B (-21%)** |

Compute: the prefix pass (~800 tokens) is ~90% Gemma layers, so 12/18 layers should cut it ~30%; the
denoise loop shrinks by about a third. Target: about 30% lower latency per chunk (107 ms compiled now,
RUNBOOK). Combined with NF4 the policy should be ~3.3 GB packed.

## 2. How pi0.5 uses its layers (why both towers lose the same layers)

`lerobot/policies/pi05/modeling_pi05.py`:

- Training and the joint forward (`compute_layer_complete`, line ~219) loop `for layer_idx in range(num_layers)`
  and run layer *i* of the backbone (`paligemma.language_model.layers[i]`) and of the expert
  (`gemma_expert.model.layers[i]`) together: one attention over the concatenated prefix + suffix tokens.
  `num_layers` comes from `paligemma.config.text_config.num_hidden_layers` (line ~472).
- At inference the prefix pass fills a KV cache, then the expert (`gemma_expert.model.forward`, line ~459)
  attends to cache entry *i* from its layer *i*.

So the expert's layer *i* is paired with the backbone's layer *i*: drop the **same indices from both**
ModuleLists. Three things must be updated after deleting the layers:

1. `text_config.num_hidden_layers` (backbone) and the expert config's `num_hidden_layers` -> 12.
2. Each kept layer's `self_attn.layer_idx` -> its new position 0..11. HF Gemma indexes the KV cache by this
   attribute (`transformers/models/gemma/modeling_gemma.py` ~line 307). If it is not renumbered, layers
   read the wrong cache slots, or a slot past the end.
3. Anything sized by the config (cache allocation) must be built after (1).

SigLIP (vision, 27 layers) is left alone in the first pass.

## 3. Which layers to drop

The last layer stays (it feeds the final norm and output head), and so does the first. Candidates:

| id | dropped (0-based) | idea |
|---|---|---|
| `late6` | 11-16 | late layers are usually most redundant (one contiguous block) |
| `every3` | 2, 5, 8, 11, 14, 16 | spread out, so no one depth range loses everything |
| `bi6` | the 6 with the lowest block influence | measured: 1 - cos(input, output) of each backbone layer over the 170 eval frames (ShortGPT) |

Pick the cut by step 1 below (no training), then fine-tune only the best one or two.

## 4. Code to write (pattern: QLoRA, `real_robot/qlora_train.py` + `pi05_samples.quantize_backbone`)

1. `drop_layers(model, drop: list[int]) -> dict` in `real_robot/pi05_samples.py`, next to
   `quantize_backbone`: deletes the layers from both towers, applies the three fixes in section 2, frees
   memory (`torch.cuda.empty_cache()`), and returns `{dropped, params_before, params_after}`.
2. `--drop-layers 11,12,13,14,15,16` on `pi05_samples`, `LerobotPolicy` / the policy server and the Makefile
   (`DROP=`). Order on load: drop, then `--quant`, then `--adapter`.
3. `real_robot/drop_train.py`: same wrapper as `qlora_train.py`, with `DROP=11,...` instead of `QUANT`; drops
   layers right after `make_policy`, before `wrap_with_peft`.
4. `real_robot/drop_scan.py` (only for `bi6`): block influence of each backbone layer on the 170 frames.

The checkpoint format does not change. A fine-tune saves a LoRA adapter (layer indices 0-11), and inference
always rebuilds the dropped model from full 016131: `--drop-layers ... --adapter <dir>`, like `--quant` +
`--adapter`. There is no separate 12-layer checkpoint to keep in sync.

Check before any training: `--drop-layers` with an empty list must reproduce 016131 exactly, and a
12-layer model must run through the CUDA-graph best-of path (`GraphDenoiser`) and the compiled path.

## 5. Experiments, in order (all offline until the last step)

Same 170 frames from the 6 unseen episodes, main instruction, scales 0.5+1, 16 samples, as in QUANTIZED.md
section 7. Metrics: action L1 to the demo, close rate when the demo closes / when it does not.
Results go to `outputs/smaller/` and are added to RESULTS.md.

1. **Zero-shot cut (~30 min per cut).** `pi05_samples --drop-layers <cut>` and then `select_eval`, for each
   cut in section 3. Expected: large damage. Pick the cut that loses the least.
2. **Fine-tune (~1 h per 1k steps).** `DROP=<cut> drop_train` with the `qlora.sh` recipe: same 94 training
   episodes, LoRA r=32 on the same targets, lr 5e-5, batch 8. Start with 2k steps and save every 500.
   Six layers are a bigger change than NF4 rounding, so expect more steps than QLoRA's 1k. If LoRA plateaus
   above 016131's error, increase the rank (r=64), or fully train the layers on both sides of the cut.
3. **Evaluate offline**, against these rows:

   | model | single (L1, closes) |
   |---|---|
   | 016131 bf16 | 0.0488, 0.63/0.20 |
   | 016131 + 1k LoRA (control) | 0.0491, 0.63/0.21 |
   | 12-layer, zero-shot | ? |
   | 12-layer + fine-tune | ? |
   | 12-layer + fine-tune + NF4 | ? |

   Bar for going live: single-sample close rate within ~0.05 of 016131 (noise level with ~38 close frames).
4. **Speed and memory.** `real_robot/quant_bench.py`, adapted: latency of the compiled single sample and of
   best-of-16, plus peak GPU memory, for 016131 vs 12 layers vs 12 layers + NF4.
5. **Live** (owner at the arm): 016131 vs 12-layer + fine-tune, interleaved, 2-3 cube spots, more than one
   trial per arm per spot. Use `outputs/verifier/quant/live_arm.sh` extended with `DROP=`. Record
   grasped / placed / released in `results/live_<date>_smaller.csv`.

## 6. Risks

- **Too damaged to recover with LoRA.** The zero-shot numbers show this early. Fall back to dropping 3-4
  layers, or distil: train the 12-layer model on 016131's action chunks (teacher outputs) as well as the demos.
- **Compile time.** Unmerged adapters made the first compile ~500 s (vs 35 s) on 2026-11-17. For live use,
  merge the adapter into the 12-layer model after evaluation; steady-state latency was unchanged either way.
- **GPU.** Fine-tuning needs the whole 3090. Sabrina's policy server (016131 on `policy.sock`) has been off
  since 2026-11-17; ask before restarting it during a training run. Never stop the JEV GPU jobs (other team).

## 7. Alternatives, if layer dropping stalls

- Distil 016131 into the 12-layer student (risk 1).
- SmolVLA (~0.45B, in lerobot as `policies/smolvla`; needs `lerobot/smolvla_base` downloaded), fine-tuned on
  the same demos: an outside small-model baseline.
- Drop SigLIP layers as well (only ~10% of the prefix compute; last).

## 8. Log

### 2026-11-18 00:11 CST: code written, 12-layer pi0.5 and SmolVLA training overnight

Owner direction (2026-11-18): reduce pi0.5's layers to shrink it, train it overnight, and also train the
even smaller model from section 7 (SmolVLA). Memory first; speed only if memory holds (2026-11-17).

**Deviations from the plan above.**
- Cut: dropped 3, 6, 9, 12, 14, 16 (kept `0,1,2,4,5,7,8,10,11,13,15,17`): first and last kept, close to
  `every3`. The zero-shot scan over cuts (section 5 step 1) and `drop_scan.py` were skipped to get an
  overnight run started; only this cut was checked zero-shot (one-episode smoke: L1 0.10 vs 0.049 for 016131).
- Recipe: LoRA **r=128** (212M trainable), lr 1e-4, 6000 steps (~0.75 epoch), batch 8, save every 2000.
  Six layers are a bigger change than NF4, so more rank and steps than QLoRA's r=32 / 1k.
- No separate `drop_train.py`: `qlora_train.py` takes `KEEP_LAYERS=` (with `QUANT=none`). Flag name is
  `--keep-layers` (the layers kept), not `--drop-layers`.

**Code (section 4 items 1-3, done).** `pi05_samples.drop_layers(model, keep)` cuts both towers, renumbers
`self_attn.layer_idx`, and sets `num_hidden_layers` in the backbone, expert and text configs. Wired into
`pi05_samples --keep-layers`, `LerobotPolicy(keep_layers=)` / `lerobot_policy --keep-layers` (applied before
`--quant`, then `--adapter`), and `KEEP_LAYERS=` in `qlora_train.py`. Checked: 3.62B -> 2.81B params (-22%);
a 15-step adapter reloads through `--keep-layers ... --adapter`. Not checked yet: empty list reproduces
016131 exactly; CUDA-graph and compiled paths with 12 layers; Makefile `DROP=`.

**SmolVLA (section 7).** `outputs/verifier/quant/train_smolvla.sh`: `train_relative` from
`lerobot/smolvla_base` (450M params, 100M trainable), cameras base -> camera1, wrist -> camera2, batch 32,
lr 1e-4, warmup 1000, 15000 steps (~7 epochs), ~0.8 s/step. Needed:
- `num2words`, installed into `~/research_vla/.pyoverlay` (the lerobot venv is shared and has no pip; the
  script sets PYTHONPATH; `.pyoverlay/` added to .gitignore).
- `real_robot/relative_actions.py`: `to_relative` / `to_absolute` accept SmolVLA's `(B, n_obs, S)` state
  (use the latest obs). pi0.5's `(B, S)` path is unchanged.

**Overnight chain.** `outputs/verifier/quant/overnight.sh`; one line per stage in
`outputs/verifier/quant/OVERNIGHT`, `DONE` at the end (exit codes there; tracebacks at the end of each log).
1. 12-layer train, ~2.4 s/step (~4 h): `outputs/pi05_12L_016131_6k`, log `outputs/pi05_12L_016131_6k.log`.
2. Offline selector eval of it: `outputs/verifier/quant/select_12L_6k.json`; table with
   `cd outputs/verifier/quant && python3 summ.py none none_lora1k nf4_qlora1k 12L_6k`.
3. SmolVLA train (~3.3 h): `outputs/smolvla_cube_15k`. No offline selector eval yet (`pi05_samples` is
   pi0.5-specific).

**Next.** Read the 12-layer row against the bar in section 5 step 3. Then: speed/memory with `quant_bench.py`
(add `--keep-layers` / `--adapter`), 12 layers + NF4, a SmolVLA sampler so `select_eval.py` can score it with
and without the verifier, then live per section 5 step 5.

**Note.** This file was briefly overwritten on 2026-11-18 by a session working from the Mac; sections 1-7 were
restored verbatim from the 2026-11-17 session transcript. A shorter overview from that session duplicated this
content and was dropped.

### 2026-11-18 09:35 CST: 12-layer result, size/speed bench; SmolVLA retrain

Offline (170 frames; L1, close rate when demo closes / when it does not):

| model | single | verifier best-of-32 | oracle |
|---|---|---|---|
| 016131 bf16 | 0.0488, 0.63/0.20 | 0.0446, 0.63/0.19 | 0.0316 |
| NF4 + QLoRA 1k | 0.0498, 0.66/0.20 | 0.0454, 0.60/0.17 | 0.0308 |
| 12 layers, 6k LoRA r=128 | 0.0499, 0.66/0.17 | 0.0457, 0.60/0.17 | 0.0293 |

Bench (`quant_bench.py`, now takes `--keep-layers/--adapter`; 3090, 20 frames; adapters unmerged; params include adapter):

| stack | params | GPU GB loaded | peak | ms N=1 | ms N=16 |
|---|---|---|---|---|---|
| 016131 bf16 | 3.62B | 7.49 | 7.81 | 360 | 423 |
| 12 layers | 3.03B | 6.65 | 6.91 | 479 | 492 |
| NF4 + QLoRA | 2.49B* | 4.20 | 4.53 | 728 | 741 |
| 12 layers + NF4 | 2.07B* | 3.46 | 3.72 | 648 | 655 |

*packed bnb weights count as half. 12 layers is slower only because the r=128 adapter runs unmerged;
`MERGE_ADAPTER=1` (bf16 only, `lerobot_policy.py`) folds it in; `bench3.sh` times that after SmolVLA
(-> `bench_12L_6k_merged.json`). 12L+NF4 was not trained as a stack (LoRA trained on bf16 12L): L1 0.051.

SmolVLA first run died at step 5000: disk full (`outputs/smolvla_cube_15k_failed_disk`). Retraining
15k steps, final checkpoint only, into `outputs/smolvla_cube_15k` (stages in `outputs/verifier/quant/BENCH2`).
Disk: ~4.6 GB free; ~257 GB used outside dirs readable without sudo (likely /var/lib/docker); old 9 GB
checkpoints dominate outputs/.

2026-11-18: owner-approved cleanup deleted the five non-LoRA runs (rubiks_bowl_v5_pi05_20261022-1534, cube_grid_rel_expert_3ep_20261031-1538, cube_grid_all_pi05_20261029-2202, rubiks_bowl_v5_straight_holdout_pi05_20261028-2100, rubiks_bowl_v5_straight_pi05_20261028-1236; 266 GB). Disk now 266 GB free. Their logs/reports outside the run dirs were kept.

### 2026-11-18 21:10 CST: SmolVLA scored; all four models side by side

SmolVLA 15k finished 12:00 (`outputs/smolvla_cube_15k/checkpoints/015000`). `pi05_samples.Sampler` now detects a
SmolVLA checkpoint (cameras base -> camera1, wrist -> camera2) and samples its N noises as one batch of N copies of
the observation (SmolVLA has no shared-prefix path here). pi0.5 path rechecked unchanged (`bench_none_recheck.json`:
L1 0.0482 as before, 370 vs 360 ms). `lerobot_policy.py`: `MERGE_ADAPTER=1` folds a LoRA adapter into bf16 weights.

Same 170 held-out frames, 32 candidates (16 noises x scales 0.5/1). Cells: action L1 to demo, close rate when the
demo closes / when it does not. Bench: 3090, 20 frames, prefix shared for pi0.5 only.

| model | params | peak GPU GB | ms N=1 | ms N=16 | single | medoid | verifier v2 | oracle |
|---|---|---|---|---|---|---|---|---|
| pi0.5 016131 | 3.62B | 7.81 | 360 | 423 | 0.0488, 0.63/0.20 | 0.0462, 0.60/0.15 | 0.0446, 0.63/0.19 | 0.0316 |
| 12 layers, adapter merged | 2.81B | 6.07 | 259 | 299 | 0.0499, 0.66/0.17 | 0.0446, 0.45/0.13 | 0.0457, 0.60/0.17 | 0.0293 |
| NF4 + QLoRA (unmerged) | 3.62B, 4-bit | 4.53 | 728 | 741 | 0.0498, 0.66/0.20 | 0.0462, 0.50/0.13 | 0.0454, 0.60/0.17 | 0.0308 |
| SmolVLA 15k | 0.45B | 1.28 | 325 | 479 | 0.0520, 0.82/0.22 | 0.0480, 0.71/0.15 | 0.0489, 0.76/0.20 | 0.0353 |

Reading:
- Memory: SmolVLA fits in 1.3 GB (6x under pi0.5); 12 layers saves 1.7 GB; NF4 3.3 GB.
- Accuracy: all within 7% of 016131 single-sample L1. SmolVLA closes on far more of the demo's close frames
  (0.82 vs 0.63) at a similar false-close rate (0.22 vs 0.20); live-relevant, since the old failure was hovering.
- Verifier: beats a single sample on every model (-6 to -9% L1) and keeps close rates, but on the two smaller
  models the medoid (no verifier) has lower L1 (12L 0.0446 vs 0.0457; SmolVLA 0.0480 vs 0.0489), though medoid
  costs close rate (12L 0.45, SmolVLA 0.71). v2 is trained from demos only; oracle shows headroom (0.029-0.035).
  Next: `verifier.py train_on_samples` (v3) on each small model's own samples from training episodes.
- Speed: 12 layers merged is 28% faster than 016131. SmolVLA is not faster despite 8x fewer params: profiled, its
  call is ~300 ms wall but ~59 ms GPU kernel time; ~12k kernel launches and ~2.2k fp32/bf16 casts per sample
  (mixed-dtype weights, eager). CUDA graph / torch.compile (cf. `GraphDenoiser` for pi0.5) is the lever; not tried.

### 2026-11-18 22:50 CST: verifier v3 per model (trained on each model's own samples): negative

`outputs/verifier/quant/v3_chain.sh`: per model, 16 noises x scales 0.5/1 on 40 training episodes (~1,190 frames;
UNSEEN never sampled), then `verifier.py train-samples` from scratch (v3) and from v2 (v3i), then `select_eval`
on the same 170 held-out frames (`VERIFIER=<dir>` now overrides v2 in `select_eval.py`). Verifier dirs
`outputs/verifier/quant/ver_<model>_{v3,v3i}`, results `select_<model>_{v3,v3i}.json`.

Held-out best-of-32, verifier pick (L1, close rate demo closes / doesn't):

| model | medoid | v2 (demos only) | v3 | v3i |
|---|---|---|---|---|
| pi0.5 016131 | 0.0462, 0.60/0.15 | **0.0446**, 0.63/0.19 | 0.0478, 0.66/0.23 | 0.0459, 0.63/0.20 |
| 12 layers | **0.0446**, 0.45/0.13 | 0.0457, 0.60/0.17 | 0.0501, 0.55/0.18 | 0.0454, 0.68/0.18 |
| NF4 + QLoRA | 0.0462, 0.50/0.13 | **0.0454**, 0.60/0.17 | 0.0498, 0.60/0.20 | 0.0475, 0.74/0.20 |
| SmolVLA | **0.0480**, 0.71/0.15 | 0.0489, 0.76/0.20 | 0.0507, 0.87/0.19 | 0.0487, 0.79/0.20 |

v3 is no better than a single sample on any model; v3i ties v2 at best. Why: it memorises the training episodes.
12 layers on its own *training* frames: v2 0.0272, v3 0.0191, v3i 0.0178, oracle 0.0153 (held-out: 0.0457 /
0.0501 / 0.0454 / 0.0293). Also a built-in shift: the policies fit their training episodes (12L single-sample L1
0.032 there vs 0.050 held-out), so training-episode candidates are tighter than what the verifier sees at test.
Same conclusion as v3 for 004033 (VERIFIER.md section 4), now without the scale mismatch.

Standing result for the thesis: v2 (policy-agnostic, demos only) cuts single-sample L1 6-9% on every model, small
ones included, without hurting close rate; the medoid matches it on L1 but loses close rate. If v3 is retried:
episode-level validation split with early stopping, all 94 training episodes and denser frames, smaller head; or
the progress scorer (VERIFIER.md section 5) instead of imitation distance.

### 2026-11-19 10:30 CST: v3 retried with an episode validation split: still no reliable gain

What changed from 11-18 (`outputs/verifier/quant/v3val_samples.sh`, `v3val_train.sh`; outputs in
`outputs/verifier/quant/v3val/`, stages in `V3VAL`):
- Data: the 53 training episodes the 11-18 run skipped were sampled too (same settings), so 86 usable episodes,
  ~2,385 frames per model (twice 11-18's).
- `verifier.py train-samples` now takes `--val-frac` (whole episodes held out; `--seed 0` gives every model the same
  17 episodes, 481 frames) and `--patience`. After each epoch it scores the held-out episodes' 32 policy samples,
  keeps the best epoch, and stops 10 epochs after the last improvement. Also `--hidden`, `--wd`, `--feat-cache`
  (DINOv2 features cached once, `v3val/feats_train.npz`) and comma-separated `--samples`.
- Four variants per model: from scratch with hidden 512 (v3) and hidden 128 + wd 0.1 (v3s); from v2 at lr 1e-4 (v3i)
  and 3e-5 (v3i5). Decision rule fixed before the held-out run: use the variant with the best validation score.
  That was v3i5 for every model.

Validation episodes (training episodes the verifier never saw) vs held-out (UNSEEN, the same 170 frames as 11-18):

| model | val: random / medoid / v2 / v3 / v3i5 | held-out: v2 | held-out: v3i5 | v3i5 - v2 (frame SE), episodes won |
|---|---|---|---|---|
| pi0.5 016131 | 0.0228 / 0.0198 / 0.0219 / 0.0246 / 0.0201 | 0.0446, 0.63/0.19 | 0.0447, 0.60/0.21 | +0.0000 (0.0014), 2/6 |
| 12 layers | 0.0311 / 0.0269 / 0.0278 / 0.0340 / 0.0261 | 0.0457, 0.60/0.17 | 0.0456, 0.63/0.17 | -0.0001 (0.0014), 3/6 |
| NF4 + QLoRA | 0.0261 / 0.0228 / 0.0246 / 0.0290 / 0.0231 | 0.0454, 0.60/0.17 | 0.0466, 0.63/0.18 | +0.0012 (0.0012), 2/6 |
| SmolVLA | 0.0279 / 0.0248 / 0.0255 / 0.0297 / 0.0249 | 0.0489, 0.76/0.20 | 0.0465, 0.76/0.21 | -0.0024 (0.0011), 4/6 |

Held-out from scratch: v3 0.0486-0.0519 and v3s 0.0507-0.0554, no better than a single sample. Per-frame numbers are
in `v3val/paired_*.json` (`v3val/paired.py` reproduces `select_eval`'s v2 means exactly); `v3val/summ_val.py`
prints the table.

Reading:
- From scratch, more data and early stopping did not help: on the validation episodes the best epoch is worse than a
  random pick on every model. A head trained on ~2,000 frames of policy samples does not carry over to new episodes
  at all; the 11-18 near-oracle scores on training frames were memorisation.
- From v2, one or two epochs at lr 3e-5 improve the validation episodes by 2-8%, but on held-out it ties v2 (two pi0.5
  models), loses (NF4) or wins (SmolVLA, -5%, about 2 SE, 4/6 episodes). Averaged over the four models the change is
  -0.0003, which is zero. One model out of four at about 2 SE is what chance gives; not a SmolVLA result.
- So the obstacle is the shift between the policy's training and held-out episodes, not verifier overfitting:
  every model is 1.5-2x as accurate on its own training episodes (single 0.024-0.033 vs 0.049-0.052 held-out),
  and a verifier tuned on those candidates learns nothing that helps where the policy is wrong. Only 6 episodes
  are held out from the policies, so no sample-trained verifier can be validated on held-out-like candidates.
- The medoid beats v2 on every model's validation episodes but only on 12 layers and SmolVLA held-out, by less than
  1 SE, and it costs close rate.

Standing result unchanged: v2 (demos only) cuts single-sample L1 6-9% on every model. Per-model training on policy
samples is closed. Next, if the verifier is to get stronger: the progress scorer (VERIFIER.md section 5), or a v2 +
consensus score with its weight tuned on training episodes. Any held-out claim needs more held-out episodes: 6 gives
an SE of about 0.0012 on a 0.045 L1, so a gain under ~5% cannot be resolved.
