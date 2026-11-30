"""Run one subtask prompt with pi0.5; stop when the arm is back at the hover pose.

Every generalist demo (demos/generalist_v1) starts and ends at HOVER_J2_TO_J6, so a
policy trained on them goes back to hover when it has finished the subtask. This
wraps real_robot.runner (all its flags pass through): once J2-J6 have moved more
than --leave-deg away from the hover and then come back within --return-deg for
--hold-checks policy calls in a row, with J1-J6 moving less than --settle-deg between
calls (a carry swinging through the hover is not an end), the episode ends as "done". --max-steps is
the fallback. The arm is left holding where it stopped, motors on.

  ~/lerobot_robot_piper/.venv/bin/python -m real_robot.subtask_run \\
      --backend piper --config real_robot/configs/piper_1.json --lerobot <ckpt> \\
      --base-offset-deg 90 --end-pose-state --policy-server default \\
      --instruction "put the duck in the bowl" --max-steps 900 [--live --yes]

The last line printed is `SUBTASK_RESULT {json}` (voice_agent reads it):
status "done" (back at hover), "timeout" (max steps, not back at hover) or
"failed" (runner error, abort or Ctrl-C), plus whether the arm ever left the hover and,
with --log-dir, the gripper's final width and command (grip_mm, grip_cmd_mm).
"""
from __future__ import annotations

import argparse
import json
import sys
import threading

import numpy as np

from .mapping import sim_to_real
from .piper import HOVER_J2_TO_J6

RESULT_TAG = "SUBTASK_RESULT"
SETTLE_DEG = 2.0


class HoverStop:
    """Policy wrapper for runner.main(wrap_policy=...). Watches the state in every
    update_obs; sets .stop once the arm has left the hover and come back."""

    def __init__(self, policy, cfg, leave_deg: float = 20.0, return_deg: float = 10.0,
                 hold_checks: int = 2, call_seed: int | None = None,
                 settle_deg: float | None = None):
        self.policy, self.cfg = policy, cfg
        self.call_seed = call_seed
        # near the hover only counts while the arm is (nearly) still: J1-J6 moved less than
        # this between two checks. A carry to the bowl (next to the base) swings through the
        # hover band fast (2026-11-24: "done" mid-carry, orange still in the gripper)
        self.settle = None if settle_deg is None else np.radians(settle_deg)
        self.prev_q = None
        self.last_motion = None
        self.hover = np.asarray(HOVER_J2_TO_J6, dtype=np.float64)
        self.leave, self.ret = np.radians(leave_deg), np.radians(return_deg)
        self.hold_checks = hold_checks
        self.stop = threading.Event()
        self.left = False
        self.near = 0
        self.checks = 0
        self.max_dev = 0.0
        self.last_dev = None

    def deviation(self, q_sim) -> float:
        """Largest |J2..J6 - hover| of the first arm, radians."""
        q = sim_to_real(np.asarray(q_sim, dtype=np.float64), self.cfg)
        return float(np.max(np.abs(q[1:6] - self.hover)))

    def watch(self, q_sim) -> None:
        dev = self.deviation(q_sim)
        q = sim_to_real(np.asarray(q_sim, dtype=np.float64), self.cfg)[:6]
        motion = None if self.prev_q is None else float(np.max(np.abs(q - self.prev_q)))
        self.prev_q, self.last_motion = q, motion
        still = self.settle is None or (motion is not None and motion < self.settle)
        self.checks += 1
        self.last_dev, self.max_dev = dev, max(self.max_dev, dev)
        if dev > self.leave:
            self.left = True
            self.near = 0
        elif self.left and dev < self.ret and still:
            self.near += 1
            if self.near >= self.hold_checks:
                self.stop.set()
        else:
            self.near = 0

    def call(self, func_name, **kw):
        if func_name == "update_obs":
            self.watch(kw["obs"]["state"])
            if self.call_seed is not None:  # per-call noise (lerobot_policy honours obs["noise_seed"])
                kw = dict(kw, obs=dict(kw["obs"], noise_seed=self.call_seed))
        return self.policy.call(func_name=func_name, **kw)

    def __getattr__(self, name):  # close(), info, ... go to the real policy
        return getattr(self.policy, name)

    def report(self) -> dict:
        return {"back_at_hover": self.stop.is_set(), "left_hover": self.left,
                "checks": self.checks, "max_dev_deg": round(float(np.degrees(self.max_dev)), 1),
                "last_dev_deg": None if self.last_dev is None
                else round(float(np.degrees(self.last_dev)), 1)}


def grip_report(log_dir: str | None, tail: int = 15) -> dict:
    """Gripper width vs command at the end, from the runner's trajectory (logged for the
    checker). Not a holding test: a held and a released Rubik's cube both ended ~6 mm wider
    than commanded (2026-11-24 voice demo); snapshots log the gripper effort for that."""
    import os
    path = os.path.join(log_dir, "trajectory.npz") if log_dir else ""
    if not os.path.exists(path):
        return {}
    z = np.load(path)
    if len(z["q_real"]) == 0:
        return {}
    q = float(np.median(z["q_real"][-tail:, 6])) * 1000
    cmd = float(np.median(z["cmd_real"][-tail:, 6])) * 1000
    return {"grip_mm": round(q, 1), "grip_cmd_mm": round(cmd, 1)}


def result(rc: int, watcher: HoverStop | None, log_dir: str | None = None) -> dict:
    rep = watcher.report() if watcher is not None else {}
    try:
        rep.update(grip_report(log_dir))
    except Exception as e:  # noqa: BLE001  the result line must still print
        rep["grip_error"] = str(e)[:200]
    if rc == 0 and rep.get("back_at_hover"):
        status = "done"
    elif rc == 0:
        status = "timeout"
    else:
        status = "failed"
    return {"status": status, "runner_rc": rc, **rep}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, add_help=False,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    # Defaults from replaying the 80 generalist demos (real_robot.hover_replay): they
    # end a median 15 deg from the hover (up to 46), so 10 deg fired on 13 of 80.
    # The async runner checks about every 5 frames (execute steps fall to latency + 2);
    # at that rate 40/30/5 (~0.8 s near hover) fires on 76 of 80, all after 85% of
    # the episode (the final lift), none mid-task; 4 never fire (timeout instead).
    ap.add_argument("--leave-deg", type=float, default=40.0,
                    help="J2-J6 must move this far from the hover before a return counts")
    ap.add_argument("--return-deg", type=float, default=30.0,
                    help="back at hover when every J2-J6 is within this")
    ap.add_argument("--hold-checks", type=int, default=5,
                    help="policy calls in a row within --return-deg")
    ap.add_argument("--settle-deg", type=float, default=SETTLE_DEG,
                    help="...and with J1-J6 moving less than this between calls (0: off)")
    ap.add_argument("--call-seed", type=int, default=None,
                    help="flow-matching noise seed for every chunk of this run, overriding the "
                         "server's --noise-seed (a retry with the same seed repeats the same attempt)")
    return ap


def main(argv=None) -> int:
    from . import runner

    ap = build_parser()
    g, rest = ap.parse_known_args(argv)
    if "-h" in rest or "--help" in rest:
        ap.print_help()
        print("\nall other flags go to real_robot.runner:")
        return runner.main(["--help"])
    if not 0 < g.return_deg < g.leave_deg:
        ap.error("need 0 < --return-deg < --leave-deg")
    if g.hold_checks < 1:
        ap.error("--hold-checks must be >= 1")

    made: list[HoverStop] = []

    def wrap(policy, args, cfg):
        w = HoverStop(policy, cfg, g.leave_deg, g.return_deg, g.hold_checks, g.call_seed,
                      g.settle_deg or None)
        made.append(w)
        print(f"hover stop: leave > {g.leave_deg:g} deg, back < {g.return_deg:g} deg "
              f"x{g.hold_checks}" + (f", noise seed {g.call_seed}" if g.call_seed is not None else ""))
        return w, w.stop

    rc = 1
    try:
        rc = runner.main(rest, wrap_policy=wrap)
    except KeyboardInterrupt:
        rc = 130
    except SystemExit as e:  # argparse errors inside runner
        rc = e.code if isinstance(e.code, int) else 1
    finally:
        log_dir = rest[rest.index("--log-dir") + 1] if "--log-dir" in rest[:-1] else None
        print(RESULT_TAG, json.dumps(result(rc, made[0] if made else None, log_dir)), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
