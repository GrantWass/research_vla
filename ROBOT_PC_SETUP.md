# Robot PC setup (2x AgileX Piper)

Machine: Alienware Area-51 R2 (`int-alienware-area-51-r2`), user `csce990`,
Ubuntu 22.04, RTX 3090 24 GB, driver 580.178. Reached over Tailscale
(`ssh csce990@100.90.226.52`, Tailscale SSH). Bring-up procedure and checks:
[REAL_ROBOT.md](REAL_ROBOT.md).

## Done (2026-10-06)

| item | state |
|---|---|
| `~/research_vla` | this repo, git checkout of `GrantWass/research_vla`; pushes over SSH with a write deploy key (`~/.ssh/research_vla_deploy`, host alias `github-research_vla` in `~/.ssh/config`) |
| `~/research_vla/.venv` | `piper_sdk` 0.6.2, `python-can`, `numpy`, `opencv-python`; 23 real-robot tests pass |
| `~/openpi` | upstream openpi, `uv sync`; `pi05_droid` checkpoint cached |
| `uv` | `~/.local/bin/uv` |
| apt | `can-utils`, `v4l-utils`, `ethtool` |
| CAN | `can0` -> `real_robot/configs/piper_1.json`, `can1` -> `piper_2.json`, 1 Mbit/s, both arms firmware S-V1.8-3 |
| checks | `verify --stage gpu` PASS; `verify --stage policy` PASS on mock frames (7 -> 8 -> 7 dims, 224x224 inputs, ~166 ms warm, 6.4 GB peak) |

Cameras seen: one Sonix UVC camera (`/dev/video0`, MJPG up to 2048x1536;
`/dev/video1` is its metadata node) and an Orbbec depth camera that is not
exposed as UVC (needs the Orbbec SDK, below).

## After every reboot (until CAN is made persistent)

```bash
sudo ip link set can0 type can bitrate 1000000 && sudo ip link set can0 up
```

```bash
sudo ip link set can1 type can bitrate 1000000 && sudo ip link set can1 up
```

## Still to install

### Needs sudo

1. **Orbbec camera permissions** (udev rules from the SDK repo; check the
   script path exists before running):

```bash
git clone https://github.com/orbbec/pyorbbecsdk.git ~/pyorbbecsdk
```

```bash
cd ~/pyorbbecsdk/scripts && sudo bash ./install_udev_rules.sh && sudo udevadm control --reload-rules && sudo udevadm trigger
```

   Then unplug and replug the Orbbec.

2. **ffmpeg** (LeRobot encodes demo videos with it):

```bash
sudo apt install -y ffmpeg
```

3. **Persistent CAN names** (optional): WeGo's `scripts/install_can_persist.sh`
   from [WeGo-Robotics/lerobot_robot_piper](https://github.com/WeGo-Robotics/lerobot_robot_piper).
   Read it before running with sudo.

### No sudo

4. **Orbbec Python SDK**: `pyorbbecsdk` into `~/research_vla/.venv`, plus an
   Orbbec reader next to `OpenCVCameras` in `real_robot/backends.py`.
5. **Teleop**: `lerobot_robot_wego_piper` (pulls in LeRobot) in its own venv
   so it cannot disturb `piper_sdk` / openpi. Then per its README:
   `piper-setup` (1 Leader / 1 Follower), `piper-calibrate` (both arms in the
   same pose, needs someone at the robots), `piper-teleop`.

### Not needed here

openpi/JAX/CUDA, `piper_sdk`, OpenCV, the NVIDIA driver: done. Fine-tuning
runs on the RTX PRO 6000 box, not this machine.

## Open questions

- Which camera is on which robot, and is each fixed or wrist-mounted? With
  one camera per robot, the configs should switch to a single `cam_high`.
- Joint readings at rest: can0 about [4, -2, 2, 9, 23, 1] deg, can1 joint 1
  about -90 deg. Confirm against the arms by eye. Joint 2 lower and joint 3
  upper limits were widened 0.1 rad because both arms rest just past them.
