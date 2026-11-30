"""Replay recorded demos through subtask_run's HoverStop and the safety limits.

No model, no robot. For every episode of a converted dataset:

- feeds observation.state to HoverStop.watch every --every frames (the
  runner calls update_obs once per chunk: about every 5 frames with --async),
  then holds the
  last frame for 3 more checks (the arm stays put when the policy is done).
  Reports whether the episode left the hover and came back, and where the
  stop fired: before ~90% of the episode means a subtask would be declared
  done mid-task.
- compares per-frame action steps with cfg.max_step_delta (the runner plays
  one chunk entry per control tick, so bigger steps get rate-limited and the
  arm lags the chunk) and the state range with joint_lower/upper.

  ~/lerobot_robot_piper/.venv/bin/python -m real_robot.hover_replay \\
      demos/generalist_v1_pi05 --config real_robot/configs/piper_1_banana.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from .config import load_config
from .subtask_run import HoverStop


def load(dataset: str):
    import pyarrow.parquet as pq

    cols = ["episode_index", "frame_index", "observation.state", "action"]
    tables = [pq.read_table(f, columns=cols) for f in
              sorted(glob.glob(os.path.join(dataset, "data", "*", "*.parquet")))]
    ep = np.concatenate([tb.column("episode_index").to_numpy() for tb in tables])
    fr = np.concatenate([tb.column("frame_index").to_numpy() for tb in tables])
    st = np.concatenate([np.stack(tb.column("observation.state").to_numpy(zero_copy_only=False)) for tb in tables])
    ac = np.concatenate([np.stack(tb.column("action").to_numpy(zero_copy_only=False)) for tb in tables])
    tasks = {}
    for f in sorted(glob.glob(os.path.join(dataset, "meta", "episodes", "*", "*.parquet"))):
        e = pq.read_table(f, columns=["episode_index", "tasks"]).to_pylist()
        tasks.update({r["episode_index"]: r["tasks"][0] for r in e})
    return ep, fr, st, ac, tasks


def replay(states: np.ndarray, cfg, every: int, base_offset: float, **hover_kw) -> dict:
    w = HoverStop(policy=None, cfg=cfg, **hover_kw)
    fired = None
    n = len(states)
    hold = hover_kw.get("hold_checks", 2) + 2
    seq = list(range(0, n, every)) + [n - 1] * hold
    for k, i in enumerate(seq):
        q = states[i, :7].astype(np.float64).copy()
        q[0] -= base_offset  # dataset frame -> runner frame
        w.watch(q)
        if w.stop.is_set():
            fired = i if k < len(seq) - hold else n  # n: only after holding the last frame
            break
    r = w.report()
    return {**r, "fired_frame": fired, "fired_frac": None if fired is None else round(fired / n, 2),
            "start_dev_deg": round(float(np.degrees(w.deviation(np.r_[states[0, :7]]))), 1),
            "end_dev_deg": round(float(np.degrees(w.deviation(np.r_[states[-1, :7]]))), 1), "frames": n}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset")
    ap.add_argument("--config", default="real_robot/configs/piper_1_banana.json")
    ap.add_argument("--every", type=int, default=5,
                    help="frames between checks (async: latency + 2, ~5 at 106 ms on the 3090)")
    ap.add_argument("--base-offset-deg", type=float, default=90.0)
    ap.add_argument("--leave-deg", type=float, default=40.0)
    ap.add_argument("--return-deg", type=float, default=30.0)
    ap.add_argument("--hold-checks", type=int, default=5)
    ap.add_argument("--settle-deg", type=float, default=0.0, help="0: off")
    ap.add_argument("--early", type=float, default=0.85, help="stop before this fraction = premature")
    ap.add_argument("--out", help="write per-episode results as JSON")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    ep, fr, st, ac, tasks = load(a.dataset)
    kw = dict(leave_deg=a.leave_deg, return_deg=a.return_deg, hold_checks=a.hold_checks,
              settle_deg=a.settle_deg or None)

    rows = []
    for e in np.unique(ep):
        m = ep == e
        order = np.argsort(fr[m])
        r = replay(st[m][order], cfg, a.every, np.radians(a.base_offset_deg), **kw)
        rows.append({"episode": int(e), "task": tasks.get(int(e), "?"), **r})

    def status(r):
        if not r["left_hover"]:
            return "never left"
        if r["fired_frame"] is None:
            return "no stop"
        if r["fired_frame"] < a.early * r["frames"]:
            return "EARLY"
        return "ok"

    print(f"HoverStop replay ({a.dataset}, check every {a.every} frames, leave {a.leave_deg} deg, "
          f"return {a.return_deg} deg, hold {a.hold_checks})")
    counts = {}
    for r in rows:
        r["status"] = status(r)
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print("status counts:", counts)
    print(f"start dev (deg): median {np.median([r['start_dev_deg'] for r in rows]):.1f}, "
          f"max {max(r['start_dev_deg'] for r in rows):.1f}; "
          f"end dev: median {np.median([r['end_dev_deg'] for r in rows]):.1f}, max {max(r['end_dev_deg'] for r in rows):.1f}")
    for r in rows:
        if r["status"] != "ok":
            print(f"  ep {r['episode']:2d} {r['status']:10s} {r['task']:42s} fired {r['fired_frame']} / "
                  f"{r['frames']}  max dev {r['max_dev_deg']}  start {r['start_dev_deg']}  end {r['end_dev_deg']}")

    # Step sizes: action deltas per frame within each episode.
    d = []
    for e in np.unique(ep):
        m = ep == e
        x = ac[m][np.argsort(fr[m])][:, :7]
        d.append(np.abs(np.diff(x, axis=0)))
    d = np.concatenate(d)
    lim = np.asarray(cfg.max_step_delta)
    print("\naction step per frame vs max_step_delta (J1..J6 rad, gripper in dataset units):")
    print("  limit ", np.round(lim, 3).tolist())
    print("  p99   ", np.round(np.percentile(d, 99, axis=0), 3).tolist())
    print("  max   ", np.round(d.max(axis=0), 3).tolist())
    print("  % over", np.round(100 * (d > lim).mean(axis=0), 2).tolist())

    q = st[:, :7].astype(np.float64).copy()
    q[:, 0] -= np.radians(a.base_offset_deg)
    from .mapping import sim_to_real
    qr = np.stack([sim_to_real(x, cfg) for x in q])
    lo, hi = np.asarray(cfg.joint_lower), np.asarray(cfg.joint_upper)
    print("\nstate range in robot units vs limits:")
    print("  lower ", np.round(lo, 3).tolist(), "\n  min   ", np.round(qr.min(0), 3).tolist())
    print("  max   ", np.round(qr.max(0), 3).tolist(), "\n  upper ", np.round(hi, 3).tolist())
    print("  closest margin per joint (rad):", np.round(np.minimum(qr.min(0) - lo, hi - qr.max(0)), 3).tolist())
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
