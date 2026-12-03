"""Save one frame per camera plus the joint state. Never moves or powers the arm.

For the planner (voice_agent): it looks at the table before planning and after
each subtask.

  ~/lerobot_robot_piper/.venv/bin/python -m real_robot.snapshot \\
      --config real_robot/configs/piper_1.json --out DIR [--backend mock]

Writes DIR/<camera>.jpg and prints `SNAPSHOT {json}`: image paths, joints
(deg, gripper mm) and, on the real arm, the end pose.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

from .config import load_config
from .piper import HOVER_J2_TO_J6

SNAPSHOT_TAG = "SNAPSHOT"


def connect(backend: str, cfg):
    if backend == "mock":
        from .backends import MockBackend

        robot = MockBackend(cfg)
    else:
        from .piper import PiperBackend

        robot = PiperBackend(cfg, passive=True)  # read only: motors left as they are
    robot.connect()
    return robot


def read_state(robot, wait_s: float = 1.0, sleep=time.sleep) -> np.ndarray:
    """Joint state; right after connect the SDK can still report all zeros."""
    q = robot.get_joint_state()
    t_end = time.monotonic() + wait_s
    while not np.any(q[:6]) and time.monotonic() < t_end:
        sleep(0.05)
        q = robot.get_joint_state()
    return q


def take(robot, out: str, backend: str) -> dict:
    import cv2

    os.makedirs(out, exist_ok=True)
    images = robot.get_images()
    paths = {}
    for name, rgb in images.items():
        path = os.path.join(out, f"{name}.jpg")
        cv2.imwrite(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        paths[name] = path
    q = read_state(robot)
    snap = {"images": paths,
            "joints_deg": [round(float(v), 1) for v in np.degrees(q[:6])],
            "gripper_mm": round(float(q[6]) * 1000, 1),
            "hover_dev_deg": round(float(np.degrees(np.max(np.abs(q[1:6] - HOVER_J2_TO_J6)))), 1),
            "t": time.time()}
    if backend != "mock":
        e = robot.get_end_pose()
        snap["end_pose_mm_deg"] = [round(float(v) * 1000, 1) for v in e[:3]] + \
            [round(float(v), 1) for v in np.degrees(e[3:6])]
        # Gripper force (piper_sdk grippers_effort, 0.001 N*m): to tell an object still in
        # the jaws from an empty gripper. Width alone could not (2026-11-24: a released cube
        # and a held cube both left the jaws ~6 mm wider than commanded).
        arm = next(iter(robot.arms.values()))
        snap["gripper_effort"] = int(arm.GetArmGripperMsgs().gripper_state.grippers_effort)
    return snap


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="real_robot/configs/piper_1.json")
    ap.add_argument("--backend", default="piper", choices=["piper", "mock"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    import faulthandler

    faulthandler.enable()  # a native crash (OpenCV / camera / CAN) prints where, instead of nothing
    faulthandler.dump_traceback_later(20, exit=True)  # a hung camera read: traceback, then exit

    robot = connect(args.backend, load_config(args.config))
    try:
        snap = take(robot, args.out, args.backend)
    finally:
        robot.close()
    print(SNAPSHOT_TAG, json.dumps(snap), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
