"""Find this computer's cameras, Piper CAN adapters and microphones; write real_robot/configs/local.json.

  make rig-probe                 # list, save one frame per camera, ask which is which, write local.json
  .venv/bin/python -m real_robot.rig_probe --list    # list only, write nothing

Read-only on hardware: opens each camera for one frame, never talks to the arms. Frames go to
verify/rig_probe/<n>.jpg so you can see which camera is the top one and which is on the wrist.
Cameras are saved by /dev/v4l/by-path (the USB port), so keep each camera in the same port.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess

from .rig import LOCAL_CONFIG, REPO

# The two Piper adapters' USB serials (gs_usb 1d50:606f), as pinned by real_robot/can_persist.sh.
KNOWN_CAN = {"003D002F5246570620323934": "can_piper1 (close arm)",
             "002200425443570A20393433": "can_piper2 (far arm)"}


def cameras() -> list[dict]:
    """One entry per capture node that has a by-path link: path, kernel name, video node."""
    out = []
    for link in sorted(glob.glob("/dev/v4l/by-path/*-video-index0")):
        if "-usbv2-" in link or "-usbv3-" in link:  # duplicate links to the same nodes
            continue
        node = os.path.realpath(link)
        name = ""
        try:
            with open(f"/sys/class/video4linux/{os.path.basename(node)}/name") as f:
                name = f.read().strip()
        except OSError:
            pass
        port = re.search(r"usb-\d+:([\d.]+):([\d.]+)", link)
        out.append({"path": link, "node": node, "name": name,
                    "port": f"{port.group(1)} if {port.group(2)}" if port else "?"})
    return out


def grab(path: str, dest: str) -> str:
    """Open the camera as the runner does (MJPG 640x480), save one frame; returns a status."""
    try:
        import cv2
    except ImportError:
        return "no OpenCV here (run with .venv/bin/python)"
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    ok, frame = False, None
    for _ in range(15):  # first frames can be empty while exposure settles
        ok, frame = cap.read()
        if ok and frame is not None and frame.mean() > 1:
            break
    cap.release()
    if not ok or frame is None:
        return "NO FRAMES (metadata node, or the camera is busy)"
    cv2.imwrite(dest, frame)
    return f"ok {frame.shape[1]}x{frame.shape[0]} -> {os.path.relpath(dest, REPO)}"


def can_links() -> list[dict]:
    out = []
    for net in sorted(glob.glob("/sys/class/net/*")):
        try:
            with open(f"{net}/type") as f:
                if f.read().strip() != "280":  # ARPHRD_CAN
                    continue
            with open(f"{net}/operstate") as f:
                state = f.read().strip()
        except OSError:
            continue
        serial = ""
        for cand in (f"{net}/device/../serial", f"{net}/device/serial"):
            try:
                with open(cand) as f:
                    serial = f.read().strip()
                break
            except OSError:
                pass
        out.append({"name": os.path.basename(net), "state": state, "serial": serial,
                    "known": KNOWN_CAN.get(serial, "")})
    return out


def mics() -> list[str]:
    try:
        out = subprocess.run(["arecord", "-l"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return ["(arecord missing: sudo apt install alsa-utils)"]
    return [l for l in out.splitlines() if l.startswith("card ")]


def report() -> list[dict]:
    cams = cameras()
    print("Cameras (/dev/v4l/by-path):")
    if not cams:
        print("  none found")
    os.makedirs(os.path.join(REPO, "verify", "rig_probe"), exist_ok=True)
    for i, c in enumerate(cams):
        if "Gemini" in c["name"] and not c["path"].endswith(":1.4-video-index0"):
            # Gemini 305: only interface 1.4 is color. Opening its depth/IR nodes hangs and wedges
            # the whole camera (color too) until it is replugged.
            c["status"] = "skipped (Orbbec depth/IR node; its color node is the :1.4 one)"
            print(f"  [{i}] {c['name']}  USB port {c['port']}\n      {c['path']}\n      {c['status']}")
            continue
        c["status"] = grab(c["path"], os.path.join(REPO, "verify", "rig_probe", f"{i}.jpg"))
        print(f"  [{i}] {c['name'] or '?'}  USB port {c['port']}\n      {c['path']}\n      {c['status']}")
    print("\nCAN adapters:")
    links = can_links()
    for l in links:
        print(f"  {l['name']:<12} {l['state']:<8} serial {l['serial'] or '?'}  {l['known'] or 'not one of the two known Piper adapters'}")
    if not links:
        print("  none: plug in the USB-CAN adapters (and see NEW_MACHINE.md step 1)")
    elif not all(l["name"] in ("can_piper1", "can_piper2") for l in links):
        print("  -> names aren't can_piper1/2 yet: sudo bash real_robot/can_persist.sh, then replug")
    print("\nMicrophones (arecord -l; the agent uses the first USB one):")
    for m in mics() or ["  none"]:
        print("  " + m)
    return cams


def ask_index(prompt: str, cams: list[dict], default: int | None) -> int | None:
    hint = f" [{default}]" if default is not None else ""
    while True:
        ans = input(f"{prompt}{hint} (number, or blank to skip): ").strip()
        if not ans:
            return default
        if ans.isdigit() and int(ans) < len(cams):
            return int(ans)
        print("  not a listed camera number")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="only list; don't write local.json")
    ap.add_argument("--out", default=LOCAL_CONFIG)
    ap.add_argument("--high", type=int, help="camera number for cam_high (skip the question)")
    ap.add_argument("--wrist", type=int, help="camera number for the close arm's cam_wrist")
    a = ap.parse_args()

    cams = report()
    if a.list or not cams:
        return
    print("\nLook at verify/rig_probe/*.jpg. cam_high = the fixed top-down camera; "
          "cam_wrist = the camera on the close arm (piper_1).")
    good = [i for i, c in enumerate(cams) if c["status"].startswith("ok")]
    high = a.high if a.high is not None else ask_index("cam_high", cams, good[0] if good else None)
    wrist = a.wrist if a.wrist is not None else ask_index(
        "cam_wrist", cams, next((i for i in good if i != high), None))
    if high is None or wrist is None:
        print("Need both cameras; nothing written.")
        return

    local = {}
    if os.path.exists(a.out):
        with open(a.out) as f:
            local = json.load(f)
    local["_note"] = "This computer's devices (make rig-probe). Gitignored; merged by real_robot.config."
    local.setdefault("piper_1", {})["cameras"] = {"cam_high": cams[high]["path"], "cam_wrist": cams[wrist]["path"]}
    # The far arm only shares the top camera in this setup (its wrist camera isn't on the generalist rig).
    p2 = local.setdefault("piper_2", {}).setdefault("cameras", {})
    p2["cam_high"] = cams[high]["path"]
    p2.setdefault("cam_wrist", cams[wrist]["path"])
    with open(a.out, "w") as f:
        json.dump(local, f, indent=2)
        f.write("\n")
    print(f"wrote {os.path.relpath(a.out, REPO)}. Next: make rig-doctor")


if __name__ == "__main__":
    main()
