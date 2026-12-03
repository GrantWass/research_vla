# Classifier-gated VLA inference on LIBERO: results and how to run

Do cheap classifiers (JEV-like judges) cut VLA compute or raise success in **closed loop**? We tested this
on the LIBERO simulator with three policies of different strength. Everything here ran in simulation;
no robot arm was used. The round-by-round lab notes are in [README.md](README.md). This file is the summary and the runbook.

## Bottom line

**No.** Neither the verifier nor the skipper beats plain 10-step chunks on any of the three models.

Setup: `libero_10`, eval inits 20:40, 200 episodes per arm, paired on the same tasks and init states
against each model's 10-step-chunk run.

| model | 10-step chunks | 5-step chunks | verifier (own classifier) | skipper (own classifier) |
|---|---|---|---|---|
| pi0.5 | **0.945** | 0.890 | 0.955 (classifier trained on pi0.5) | 0.935 |
| pi0 | **0.863** | 0.758 | 0.866 | 0.842 |
| SmolVLA | **0.470** | 0.380 | 0.435 | 0.375 |

- **Verifier:** on calls the classifier flags as risky, draw 4 samples and execute the one with the lowest
  predicted failure.
- **Skipper:** a learned gate that skips a policy call and keeps executing the old chunk. The SmolVLA
  skipper scored 0.375 vs 0.470 (27 wins, 46 losses) while making 1.68× the calls. On pi0 it made 1.45×
  the calls for 2 points less.

## Findings

1. **The classifiers learn something, but it doesn't help.** AUC is 0.63–0.74, both for predicting failure
   (outcome judge) and for predicting when a call is safe to skip (skip judge). But picking a different
   sample from the same policy doesn't change which episodes fail. Skipping calls only adds compute or
   loses success. The "it helps weaker models" effect we saw open loop on the Piper does not appear in
   closed loop here.
2. **Single runs are noisy.** Two identical pi0 verifier runs scored 0.905 and 0.826. A 2–3 point gap
   between arms means nothing at 200 episodes.
3. **The finding that holds: 10-step chunks beat 5-step on every model.** The gap grows as the model
   weakens: +5.5 points on pi0.5, +10.5 on pi0, +9 on SmolVLA. That's half the calls and higher success,
   a cleaner result than any gate we tried. Chunk length itself doesn't decide who fails: in probe runs
   with a random length of 3, 5 or 10 steps per call, the failure rate was flat (pi0 15.9/15.7/15.4%,
   SmolVLA 60/62/61%).
4. **For the paper:** on LIBERO a classifier is only worth something if it triggers an intervention that
   changes the outcome, such as re-grasping, handing off to a planner or human, or switching policy.
   Re-sampling the same policy and changing the chunk length don't.

Also tested:
- **Real DVAC** (denoising-variance chunk length, arXiv 2606.03847): 0.925 on pi0.5 at 0.62× the calls.
  It does not beat 10-step chunks.
- **PAV-style outcome judge picking k in {3, 5, 10}:** 0.935 at 0.82× the calls.
- **pi0.5 on libero_90:** 0.31, all-or-nothing by task (57 of 89 tasks at 0%, 22 at 100%), so there's no
  headroom for choosing between samples.

## Code

| file | what it does |
|---|---|
| `server.py` | openpi policy (pi0.5 or pi0) behind a websocket. Per-request knobs: `_n` (noise samples, batched), `_steps` (denoising steps), `_traj` (also return DVAC's per-index variance score). |
| `smol_server.py` | SmolVLA (`HuggingFaceVLA/smolvla_libero`, lerobot) behind the same protocol. No DVAC score (returns zeros). |
| `client.py` | LIBERO rollouts with every gate. One jsonl line per episode, with per-call features and labels. |
| `queue.sh` | Runs a queue file of arms one at a time, 5 sim workers per arm. Exits when the queue is empty. |
| `report.py` | Success, calls, GPU time, and paired wins/losses vs `always` for every arm in a runs dir. |
| `train_judge.py` | Skip judge from a 4-sample replan-5 run (label: stale remainder close to a fresh chunk). |
| `train_horizon.py` | Outcome judge (PAV-style), one logistic model per chunk length, trained on `probe` runs, calls before step 250 only (all failures are timeouts, so later calls leak the label). |
| `thr75.py` | Verifier threshold: 75th percentile of predicted risk on probe calls. |
| `stall.py` | AUC of the causal stall detector. |
| `results/` | Trained judges (`judge*.json`, `horizon*.json`) and training reports (`*.rep`). Episode logs (`*.jsonl.gz`, 43 MB) are not committed (see below). |

**Gates** (`client.py --gate`):

| gate | behavior |
|---|---|
| `always` | replan every 5 steps (openpi default) |
| `never` | replan every 10 steps |
| `random` | random skip; probability set by `--thr` |
| `logit:JUDGE.json` | learned skip judge |
| `dvac` | 4-sample variance |
| `dvac_real` | single-sample DVAC |
| `stall` | stall detector |
| `probe` | random k in {3, 5, 10}, for judge training |
| `horizon:H.json` | per-k outcome judge |
| `verify:H.json` | the verifier: `--thr` sets the risk threshold, `--n` the number of samples |
| `reset:H.json` | go home and retry on alarm |

**Client flags:**
- `--inits A:B` selects init states.
- `--tasks` selects tasks.
- `--port` selects the server.
- `--res` sets the image size: 224 for openpi, 256 for SmolVLA.

## How to run

Everything runs on a Linux box with a GPU (we used the robot PC's 3090, `ssh csce990@100.90.226.52` on
Nick's tailnet). Paths assume `~/openpi` (openpi checkout with `.venv` and the LIBERO client venv at
`examples/libero/.venv`, see `examples/libero/README.md` "Without Docker"), this repo at
`~/research_vla`, and a runs dir `~/libero_runs`.

First LIBERO run: pre-create `~/.libero/config.yaml` or pipe `n` into the first run, or it waits on a
prompt.

### 1. Start a policy server

```bash
# pi0.5 (port 8000) or pi0 (port 8001); checkpoints download from gs://openpi-assets
cd ~/openpi && XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.55 \
  nohup .venv/bin/python ~/research_vla/libero_gate/server.py --config pi0_libero --port 8001 \
  > ~/libero_runs/server_pi0.log 2>&1 &
```

```bash
# SmolVLA (port 8002): lerobot 0.4.x venv; msgpack, websockets and num2words go in a side dir so the
# shared venv is untouched
uv pip install --python <lerobot venv python> --target ~/smol_deps msgpack websockets==15.0.1 num2words
```

```bash
PYTHONPATH=~/smol_deps:~/openpi/packages/openpi-client/src nohup <lerobot venv python> \
  ~/research_vla/libero_gate/smol_server.py --port 8002 > ~/libero_runs/server_smol.log 2>&1 &
```

Wait for `listening` in the server log.

### 2. Queue the arms

One line per arm, `NAME|client args`. Example for pi0 (for SmolVLA, add `--res 256` and use port 8002):

```text
pi0_never|--inits 20:40 --gate never --port 8001
pi0_always|--inits 20:40 --gate always --port 8001
pi0_probe_a|--inits 0:20 --gate probe --seed 7 --port 8001
pi0_probe_b|--inits 40:50 --gate probe --seed 7 --port 8001
pi0_trainA|--inits 0:20 --gate always --n 4 --port 8001
```

```bash
cd ~/libero_runs && nohup ~/research_vla/libero_gate/queue.sh queue_pi0 > queue_pi0.out 2>&1 &
```

The queue runs about 30–60 min per 200-episode arm when it has the GPU to itself, and exits when
`queue_pi0.txt` has no lines left.

### 3. Train the classifiers and run the gated arms

```bash
PY=~/openpi/examples/libero/.venv/bin/python; G=~/research_vla/libero_gate; cd ~/libero_runs
```

```bash
# outcome judge (verifier) from the probe runs, and its 25%-flag threshold
$PY $G/train_horizon.py horizon_pi0.json pi0_probe_a.jsonl pi0_probe_b.jsonl
```

```bash
T=$($PY $G/thr75.py horizon_pi0.json pi0_probe_a.jsonl pi0_probe_b.jsonl)
```

```bash
# skip judge from the 4-sample replan-5 run
$PY $G/train_judge.py pi0_trainA.jsonl judge_pi0.json
```

```bash
echo "pi0_verify_own|--inits 20:40 --gate verify:$HOME/libero_runs/horizon_pi0.json --thr $T --n 4 --port 8001" >> queue_pi0.txt
```

```bash
echo "pi0_logit50|--inits 20:40 --gate logit:$HOME/libero_runs/judge_pi0.json --thr 0.5 --port 8001" >> queue_pi0.txt
```

```bash
nohup $G/queue.sh queue_pi0 > queue_pi0.out 2>&1 &
```

### 4. Report

```bash
~/openpi/examples/libero/.venv/bin/python ~/research_vla/libero_gate/report.py ~/libero_runs
```

For the paired comparisons against 10-step chunks, match episodes on `(task, init)` against the `*_never`
arm, as in the tables above. `report.py` pairs against `always`.

## Things that bit us

- **The robot PC is shared.** Other users' servers can take the GPU at any time. On 12-01 our servers
  died when two generalist servers started. Measure cost as calls × samples, not GPU ms, which were
  measured under contention.
- **Don't pattern-kill.** `pkill -f` with a pattern can match your own ssh command; kill by PID.
- **Time-in-episode leaks the label.** Every LIBERO failure is a timeout, so late calls exist only in
  failing episodes. Train outcome judges only on calls before step 250, without the time feature.
- **pi0 replan-10 has 190 episodes, not 200.** One worker lost its connection, which left a gap at task 9,
  inits 30:40.

## Where the raw logs are

Per-episode logs (`*.jsonl.gz`, one line per episode with per-call features) live in `results/` on the
author's Mac and in `~/libero_runs` on the robot PC. They are not committed because of their size.
