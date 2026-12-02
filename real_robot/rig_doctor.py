"""Is this computer ready for the voice agent? Read-only: never powers or moves an arm.

  make rig-doctor            # every check, PASS / WARN / FAIL with the fix
  make rig-doctor FAST=1     # skip the slow ones (torch CUDA import, camera frames, Claude call)

Runs with any python3; each venv is checked by running it. Exit code 1 if anything FAILs.
"""
from __future__ import annotations

import argparse
import glob
import os
import platform
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from real_robot.rig import LOCAL_CONFIG, REPO, RIG_ENV, setting  # noqa: E402

RESULTS: list[tuple[str, str]] = []
COLOR = {"PASS": "\033[32m", "WARN": "\033[33m", "FAIL": "\033[31m"}


def out(level: str, what: str, fix: str = "") -> None:
    RESULTS.append((level, what))
    tag = f"{COLOR[level]}{level}\033[0m" if sys.stdout.isatty() else level
    print(f"[{tag}] {what}" + (f"\n       fix: {fix}" if fix else ""))


def run(cmd: list[str], timeout: float = 60, **kw) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=REPO,
                              stdin=subprocess.DEVNULL, **kw)
    except (FileNotFoundError, PermissionError) as e:
        return subprocess.CompletedProcess(cmd, 127, "", str(e))
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", f"timed out after {timeout:.0f} s")


def check_system() -> None:
    arch = platform.machine()
    out("PASS", f"{platform.system()} {arch}" + ("" if arch == "x86_64" else
        " (LeRobot venv from scripts/rig/lerobot_aarch64.sh; the venv check below tests it)"))
    try:
        with open("/etc/os-release") as f:
            pretty = next((l.split("=", 1)[1].strip().strip('"') for l in f if l.startswith("PRETTY_NAME")), "?")
        out("PASS" if "Ubuntu" in pretty else "WARN", f"OS {pretty}",
            "" if "Ubuntu" in pretty else "tested on Ubuntu 22.04")
    except OSError:
        out("WARN", "no /etc/os-release (not Linux?)", "the robot stack needs Linux (SocketCAN, v4l2)")
    for tool, pkg in (("arecord", "alsa-utils"), ("ip", "iproute2"), ("git", "git"), ("rsync", "rsync"),
                      ("candump", "can-utils")):
        if not shutil.which(tool):
            out("FAIL" if tool in ("arecord", "ip", "git") else "WARN", f"{tool} missing",
                f"sudo bash scripts/rig/setup.sh sudo   (installs {pkg})")
    uv = os.path.join(REPO, ".tools", "bin", "uv")
    if not (os.path.exists(uv) or shutil.which("uv") or os.path.exists(os.path.expanduser("~/.local/bin/uv"))):
        out("FAIL", "uv missing", "bash scripts/rig/setup.sh user")


def check_gpu() -> None:
    p = run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"])
    if p.returncode != 0:
        out("FAIL", "no NVIDIA GPU / driver (nvidia-smi failed)",
            "sudo ubuntu-drivers install, reboot. pi0.5 needs CUDA; Whisper falls back to CPU")
        return
    name, mem, drv = [s.strip() for s in p.stdout.splitlines()[0].split(",")]
    if not mem.strip().isdigit():  # unified memory (GB10 / DGX Spark): the GPU shares system RAM
        with open("/proc/meminfo") as f:
            mem = str(int(f.readline().split()[1]) // 1024)
        name += " (unified memory)"
    gb = int(mem) / 1024
    if gb < 20:
        out("FAIL", f"GPU {name}, {gb:.0f} GB: pi0.5 (bf16, ~7 GB weights + compile) has been run on 24 GB",
            "use a >= 24 GB GPU, or serve the policy from another box (docs/serving.md)")
    else:
        out("PASS", f"GPU {name}, {gb:.0f} GB, driver {drv}")
    if int(drv.split(".")[0]) < 570:
        out("WARN", f"driver {drv} is older than the robot PC's 580", "torch 2.10 cu128 wants driver >= 570")


def check_venvs(fast: bool) -> None:
    repo_py = os.path.join(REPO, ".venv", "bin", "python")
    p = run([repo_py, "-c", "import piper_sdk, cv2, can; print(cv2.__version__)"])
    out("PASS" if p.returncode == 0 else "FAIL", "repo .venv (piper_sdk, OpenCV)" +
        ("" if p.returncode == 0 else f": {p.stderr.strip().splitlines()[-1] if p.stderr.strip() else 'missing'}"),
        "" if p.returncode == 0 else "make robot-venv")

    lp = setting("LEROBOT_PY")
    code = ("import lerobot, torch; print(torch.__version__, torch.cuda.is_available())" if not fast
            else "import importlib.util as u; assert u.find_spec('lerobot') and u.find_spec('torch'); print('ok')")
    p = run([lp, "-c", code], timeout=180)
    if p.returncode != 0:
        out("FAIL", f"LeRobot venv {lp}: {(p.stderr.strip().splitlines() or ['missing'])[-1]}",
            "bash scripts/rig/setup.sh user   (or set LEROBOT_PY in rig.env)")
    elif "False" in p.stdout:
        out("FAIL", f"LeRobot venv imports, but torch sees no CUDA ({p.stdout.strip()})", "check nvidia-smi / driver")
    else:
        out("PASS", f"LeRobot venv {lp} ({p.stdout.strip()})")

    vp = os.path.join(REPO, "voice_agent", ".venv", "bin", "python")
    p = run([vp, "-c", "import anthropic, faster_whisper"])
    out("PASS" if p.returncode == 0 else "FAIL", "voice_agent/.venv (anthropic, faster-whisper)",
        "" if p.returncode == 0 else "bash voice_agent/setup.sh")


def check_claude(fast: bool) -> None:
    sys.path.insert(0, REPO)
    try:
        from voice_agent.brain import claude_cli
        cli = claude_cli()
    except Exception as e:  # noqa: BLE001
        out("FAIL", f"Claude Code CLI not found ({e})",
            "curl -fsSL https://claude.ai/install.sh | bash   then run `claude` once and log in")
        return
    if fast:
        out("PASS", f"Claude Code at {cli} (login not checked with FAST=1)")
        return
    p = run([cli, "-p", "Reply with the single word: ok", "--model", "claude-haiku-5-5"], timeout=90)
    if p.returncode == 0 and "ok" in p.stdout.lower():
        out("PASS", f"Claude Code at {cli}, logged in (test call answered)")
    else:
        out("FAIL", f"Claude Code at {cli} did not answer: {(p.stderr or p.stdout).strip()[:200]}",
            "run `claude` in a terminal and log in (/login), then rerun")


def check_models() -> None:
    ckpt = setting("GENERALIST_CKPT")
    if os.path.exists(os.path.join(ckpt, "model.safetensors")):
        out("PASS", f"checkpoint {os.path.relpath(ckpt, REPO)}")
    else:
        out("FAIL", f"no checkpoint at {ckpt}", "bash scripts/rig/setup.sh fetch   (copies it from the robot PC)")
    hub = os.path.join(setting("HF_HOME", "~/.cache/huggingface"), "hub")
    if glob.glob(os.path.join(hub, "models--google--paligemma-3b-pt-224", "snapshots", "*", "tokenizer*")):
        out("PASS", "PaliGemma tokenizer in the HF cache")
    else:
        out("FAIL", "PaliGemma tokenizer not cached (gated model: the server can't download it without a token)",
            "bash scripts/rig/setup.sh fetch   (or huggingface-cli login with an account that accepted its license)")


def check_rig(fast: bool) -> None:
    local = os.environ.get("RIG_LOCAL_CONFIG") or LOCAL_CONFIG
    if os.path.exists(local):
        out("PASS", f"{os.path.relpath(local, REPO)} present")
    else:
        out("WARN", "no real_robot/configs/local.json: using the old robot PC's camera paths", "make rig-probe")
    try:
        from real_robot.config import load_config
        cfg = load_config(os.path.join(REPO, "real_robot", "configs", "piper_1_clamp.json"))
    except Exception as e:  # noqa: BLE001
        out("FAIL", f"piper_1_clamp.json does not load: {e}", "check real_robot/configs/local.json")
        return

    for arm, iface in [("close arm", cfg.arms["arm"])]:
        try:
            with open(f"/sys/class/net/{iface}/operstate") as f:
                state = f.read().strip()
            with open(f"/sys/class/net/{iface}/flags") as f:
                up = int(f.read(), 16) & 1
        except OSError:
            out("FAIL", f"{arm}: CAN interface {iface} missing",
                "plug in the USB-CAN adapter; first time on this PC: sudo bash real_robot/can_persist.sh, then replug")
            continue
        if up:
            out("PASS", f"{arm}: {iface} up ({state})")
        else:
            out("FAIL", f"{arm}: {iface} is down",
                f"sudo ip link set {iface} type can bitrate 1000000 && sudo ip link set {iface} up")

    def resolve_device(dev):  # real_robot.cameras.resolve_device, without its numpy import
        if not isinstance(dev, str) or "|" not in dev:
            return dev
        alts = dev.split("|")
        return next((d for d in alts if os.path.exists(d)), alts[0])

    repo_py = os.path.join(REPO, ".venv", "bin", "python")
    for name in cfg.camera_names:
        dev = resolve_device(cfg.cameras.get(name, ""))
        if isinstance(dev, str) and dev.startswith("/dev/") and not os.path.exists(dev):
            out("FAIL", f"camera {name}: {dev} not present", "plug it into the same USB port, or make rig-probe")
            continue
        if fast:
            out("PASS", f"camera {name}: {dev} present")
            continue
        code = ("import cv2,sys; c=cv2.VideoCapture(sys.argv[1] if not sys.argv[1].isdigit() else int(sys.argv[1]));"
                "c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'));"
                "ok=any(c.read()[0] for _ in range(15)); print('ok' if ok else 'none')")
        p = run([repo_py, "-c", code, str(dev)], timeout=30)
        if "ok" in p.stdout:
            out("PASS", f"camera {name}: frames from {dev}")
        else:
            out("FAIL", f"camera {name}: no frames from {dev} {p.stderr.strip()[-150:]}",
                "busy (another process has it?) or the wrong node: make rig-probe")

    p = run(["arecord", "-l"])
    usb = [l for l in p.stdout.splitlines() if l.startswith("card ") and "usb" in l.lower()]
    mic = setting("MIC")
    if mic:
        out("PASS", f"microphone set in rig.env: {mic}")
    elif usb:
        out("PASS", f"USB microphone: {usb[0]}")
    else:
        out("WARN", "no USB microphone (voice mode will use PulseAudio's default input)",
            "plug one in; test with: voice_agent/.venv/bin/python -m voice_agent.speech")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    print(f"rig.env: {'present' if os.path.exists(RIG_ENV) else 'none (defaults)'}  |  repo {REPO}\n")
    for fn in (check_system, check_gpu, lambda: check_venvs(a.fast), check_models,
               lambda: check_claude(a.fast), lambda: check_rig(a.fast)):
        fn()
    fails = sum(l == "FAIL" for l, _ in RESULTS)
    warns = sum(l == "WARN" for l, _ in RESULTS)
    print(f"\n{fails} FAIL, {warns} WARN" + ("  -> ready: make voice (DRY=1 first)" if not fails else ""))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
