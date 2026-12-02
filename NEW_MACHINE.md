# Moving the voice agent to a new computer

This guide sets up a new PC to run the Piper generalist with voice and Claude:
you speak, Claude plans, pi0.5 moves the close arm, and Claude checks the result.
It takes about 30–45 minutes, mostly downloads. Nothing in steps 1–5 moves an arm.

## What the computer needs

- **OS:** Ubuntu 22.04 (24.04 should work), x86_64.
- **GPU:** NVIDIA with at least 24 GB (the old PC has an RTX 3090) and driver 570 or newer.
- **USB:**
  - 2 USB-CAN adapters (one per arm). Their serials are already known, so names follow the adapters.
  - The top camera (`cam_high`).
  - The wrist camera on the close arm (Orbbec Gemini 305). Use a USB 3 port and a short cable: it has dropped to USB 2 before.
  - A USB microphone.
- **Network:** Tailscale on Nick's tailnet for step 3. It copies the 7 GB checkpoint from the old robot PC (`csce990@100.90.226.52`).
- **Accounts:** a Claude login (Claude Code). No API key is needed.

## Steps

```bash
git clone -b robot/jev-pipeline git@github.com:GrantWass/research_vla.git ~/research_vla
cd ~/research_vla
```

The repo is private, so the new PC needs GitHub access: `gh auth login` and then `gh repo clone GrantWass/research_vla -- -b robot/jev-pipeline`, or an SSH key added to your account.

**1. System (sudo, once).** This installs:
- apt packages;
- the CAN adapter names `can_piper1` / `can_piper2`, brought up at 1 Mbit/s on every boot;
- the Orbbec USB rule;
- the `dialout`, `video` and `audio` groups.

```bash
sudo bash scripts/rig/setup.sh sudo
```

Then replug both CAN adapters, and log out and back in.
If `nvidia-smi` fails, install a driver first (`sudo ubuntu-drivers install`) and reboot.

**2. Software (no sudo).** This installs:
- uv;
- the repo venv;
- the LeRobot venv: pi0.5 with torch, about 6 GB;
- the voice venv: Whisper and the Claude SDK;
- Claude Code.

It writes `rig.env`.

```bash
bash scripts/rig/setup.sh user
claude          # once: /login with your Claude account, then /exit
```

**3. Model files.** This copies the run 1 checkpoint and the PaliGemma tokenizer from the old PC. The tokenizer is gated on Hugging Face, so the server can't download it without a token.

```bash
bash scripts/rig/setup.sh fetch                     # default SRC=csce990@100.90.226.52
SRC=user@otherhost bash scripts/rig/setup.sh fetch  # from somewhere else
```

**4. Cameras.** This lists every camera and saves one frame from each to `verify/rig_probe/<n>.jpg`. It asks which camera is the top one and which is on the wrist, then writes `real_robot/configs/local.json`. It also lists the CAN adapters and microphones.

```bash
make rig-probe
```

**5. Check.** This is read-only. It checks the GPU, the venvs, the checkpoint, the Claude login, the CAN links, camera frames and the microphone. Each line shows PASS, WARN or FAIL, and each FAIL comes with its fix.

```bash
make rig-doctor          # FAST=1 skips the torch import, camera frames and the Claude test call
```

**6. Microphone test** (optional). Press Enter, speak, press Enter. It prints what Whisper heard.

```bash
voice_agent/.venv/bin/python -m voice_agent.speech
```

## Using it

```bash
make voice-dry     # policy runs, Claude plans and checks, the arm does NOT move
make voice         # live: hand on the e-stop
```

- The first run starts the policy server in the background. Loading and compiling take about 1–2 minutes. Its log is `outputs/server_voice_demo.log`. Later runs reuse it.
- **To give a command:** press Enter, speak ("put the duck in the bowl"), and press Enter again. You can also type the command. Press `q` to quit.
- Ctrl-C stops the current step, and the arm holds where it is.
- **Logs:** `voice_agent/logs/<time>/`.
- **To stop the policy server and free the GPU:**

  ```bash
  make policy-server-stop POLICY_SOCK=$HOME/.cache/real_robot/gen_run1.sock
  ```

- **Commands it knows:** 5 skills over the duck, orange, Rubik's cube, blue needoh and bowl (`voice_agent/skills.py`).
- **Skipping Claude for plain commands:** add `--brain router`. Extra flags pass through:

  ```bash
  bash voice_agent/demo.sh --brain router
  ```

## What lives where (per machine)

| File | Holds | Written by |
|---|---|---|
| `rig.env` | `LEROBOT_PY`, `GENERALIST_CKPT`, `GENERALIST_SOCK`, `CLAUDE_BIN`, `MIC`, `WHISPER_MODEL` | `setup.sh user`; edit by hand ([rig.env.example](rig.env.example)) |
| `real_robot/configs/local.json` | camera devices per arm config (`piper_1`, `piper_2`) | `make rig-probe` |

Both files are gitignored. With neither file, every default is the old robot PC's layout, so that PC still works unchanged. A variable set in the shell overrides `rig.env`.

## When something's wrong

| Symptom | Fix |
|---|---|
| `can_piper1 missing` | Adapter unplugged, or step 1 not run. `ip -br link` should list it. Other adapters than the two known ones: `make rig-probe` shows each serial, then `sudo SERIAL1=<close> SERIAL2=<far> bash real_robot/can_persist.sh`. |
| `can_piper1 is down` | `sudo ip link set can_piper1 type can bitrate 1000000 && sudo ip link set can_piper1 up` (the systemd unit normally does this) |
| A camera has no frames | Another process has it open, or it moved USB port: rerun `make rig-probe`. |
| Wrist camera vanishes mid-run | USB 3 link dropped to USB 2. Reseat the cable. The config can list both ports as `pathA\|pathB` (see `piper_1.json`). |
| `Claude Code ... did not answer` | Run `claude` and `/login`. |
| Policy server never comes up | `tail outputs/server_voice_demo.log`: usually a missing checkpoint or tokenizer (step 3) or no CUDA (step 5). |
| Wrong mic | `voice_agent/.venv/bin/python -m voice_agent.speech --list`, then set `MIC=` in `rig.env`. |

## Other platforms

- **aarch64** (DGX Spark, Jetson): `requirements/lerobot.txt` pins x86_64 CUDA 12 wheels (torch 2.10). Build the LeRobot venv by hand instead:
  1. Install the platform's torch.
  2. Install `lerobot==0.4.4`, `peft` and transformers at the commit in that file.
  3. Set `LEROBOT_PY` in `rig.env`.
- **Policy on another GPU box:** see [docs/serving.md](docs/serving.md). The agent only needs `real_robot.subtask_run` to reach a policy server.

The full rig reference (arm roles, hover pose, safety) is [docs/robot.md](docs/robot.md). The agent's behaviour is described in [voice_agent/README.md](voice_agent/README.md).
