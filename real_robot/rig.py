"""Per-machine settings, so the same checkout runs on any rig PC (NEW_MACHINE.md).

Two gitignored files at the repo root hold everything that differs between computers:

- `rig.env`: KEY=value lines (template: rig.env.example). Read by the Makefile, voice_agent/demo.sh
  and setting() below. A real environment variable wins over the file.
- `real_robot/configs/local.json`: robot config overrides (camera devices, CAN names), merged into
  the matching config file by real_robot.config. Written by `make rig-probe`.

With neither file present everything falls back to the original robot PC's layout.
"""
from __future__ import annotations

import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RIG_ENV = os.path.join(REPO, "rig.env")
LOCAL_CONFIG = os.path.join(REPO, "real_robot", "configs", "local.json")

DEFAULTS = {
    "LEROBOT_PY": "~/lerobot_robot_piper/.venv/bin/python",
    "GENERALIST_CKPT": "outputs/generalist_v1_rel_lora32_2ep_20261122-2237/checkpoints/011124/pretrained_model_merged",
    "GENERALIST_SOCK": "~/.cache/real_robot/gen_run1.sock",
    "WHISPER_MODEL": "small.en",
    "EXECUTE_STEPS": "8",  # actions run from each 50-step pi0.5 chunk before the next one replaces it
    "MIC": "",
}


def read_env_file(path: str = RIG_ENV) -> dict[str, str]:
    """KEY=value lines; # comments, blank lines and optional quotes/`export ` are allowed."""
    out: dict[str, str] = {}
    try:
        with open(path) as f:
            lines = f.read().splitlines()
    except OSError:
        return out
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.removeprefix("export ").partition("=")
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "'\"":
            val = val[1:-1]
        out[key.strip()] = val
    return out


def setting(key: str, default: str | None = None, path: str = RIG_ENV) -> str:
    """Environment, then rig.env, then DEFAULTS. `~` is expanded; a relative path that exists
    under the repo is made absolute."""
    val = os.environ.get(key)
    if val is None:
        val = read_env_file(path).get(key)
    if val is None:
        val = default if default is not None else DEFAULTS.get(key, "")
    val = os.path.expanduser(val)
    if val and not os.path.isabs(val) and os.path.exists(os.path.join(REPO, val)):
        val = os.path.join(REPO, val)
    return val


def local_overrides(path: str | None = None) -> dict:
    """{config file stem: {key: value}} from local.json ($RIG_LOCAL_CONFIG overrides the path)."""
    import json

    path = path or os.environ.get("RIG_LOCAL_CONFIG") or LOCAL_CONFIG
    try:
        with open(path) as f:
            raw = json.load(f)
    except FileNotFoundError:
        return {}
    return {k: v for k, v in raw.items() if not k.startswith("_")}
