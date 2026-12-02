# Next steps, in order

**Paused 2026-11-19** until the owner's harder-task demos land: read [STATE.md](STATE.md) first; its section 5 supersedes items 8-10 below.

1. **Read the JEV-9B 3-D results** (`outputs/jev_lora_3d/train_report.json`). If sideways direction stays
   poor, it is the same coverage gap as JEV-lite: wait for collected data (step 3).
2. **Live A/B, 10 trials each** (RUNBOOK): `JEV=off` vs `--recover descend` vs `--recover align`, checkpoint
   `004033`, config `piper_1_clamp.json`, homing before each trial. Record the real outcome per attempt.
   This is the first live test of JEV-lite in the loop, the hover rule and align.
3. **Arm collection** (`jevlite_collect`, ~5 min per cube position, 3-5 positions): fills the overshoot /
   sideways buckets. Retrain the offset ensemble and buckets with `--collected`; re-run JEV-9B 3-D with the
   collected frames added.
4. **Flywheel**: label the A/B attempts (`jevlite_live template/build`), retrain JEV-lite with `--live`,
   compare on the next session.
5. **Per-rig data**: when the camera mount or scene changes, record ~50 demos; train on all sessions
   (`model_2sess_g4` recipe).
6. **Real multi-object demos** (full-length, not stubs) to measure and train cross-object judging.
7. Optional: serve the JEV-9B 3-D adapter (strip `lm_head.base_layer` like `adapter_vllm`) and add
   `--offset-model jev` so align can ask JEV-9B directly; compare to JEV-lite closed-loop.
8. **Quantized pi0.5 + verifier**: done (2026-11-17). NF4 and NF4 + QLoRA both placed live (1/1 each, RESULTS
   section 8); verifier arms skipped (no failure to fix). Next: item 9.
9. **Layer-dropped pi0.5** (SMALLER.md): drop 6 of 18 layers from 016131 in both towers, LoRA fine-tune to
   recover, compare accuracy / latency / memory, then live. Code written; 12-layer model and SmolVLA training overnight 2026-11-18 (SMALLER.md section 8).
10. **Skip calls when the last chunk still holds** (SKIP.md, offline 2026-11-19): a near-free judge skips ~25% of
   calls for ~5% more action error on 016131, SmolVLA and 12 layers. Next: shadow on the arm, then the A/B.
