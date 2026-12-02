"""Check recorded generalist demos (docs/generalist_dataset.md): one line per episode, flags, image sheets.

  ~/lerobot_robot_piper/.venv/bin/python scripts/check_generalist.py [--root demos/generalist]
      [--sheets DIR] [--only TASK ...]

Per episode: length, start height and pose (the hover), gripper start / max / end,
grasp cycles (open, then close), idle time at the end, follow lag (action vs the
follower 5 frames later), largest frame gap. Flags what the doc asks against:

  start      far from the hover pose (J2 4.5, J3 -20.2 deg, +-12): the leader was
             lifted or dropped before recording began
  grip0      gripper not closed at the start (> 10 mm)
  idle       still for > 1.5 s before Enter (teaches hovering)
  lag        follow lag p95 > 25 deg (leader moved faster than the follower; the
             rubiks_bowl_v5 / cube_grid_a training demos: median 12-13, max 35)
  gap        a frame gap > 50 ms (dropped frames)
  empty      pick task ending with the gripper shut (< 15 mm): nothing held
  noclose    grasp task with no open-close cycle
  push-open  push task with the gripper opened (> 20 mm)

Sheets (--sheets): <task>.jpg, a row per episode: top camera at start, 1/3, 2/3,
end, then the wrist camera at the end.
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np

HOVER_J2_J3 = (4.5, -20.2)
FPS = 30


def grasp_cycles(grip_mm: np.ndarray) -> list[float]:
    """Seconds at which the gripper, after opening past 30 mm, closes by 10+ mm."""
    out, peak, opened = [], 0.0, False
    for i, v in enumerate(grip_mm):
        if v > 30:
            opened, peak = True, max(peak, v)
        if opened and v < peak - 10:
            out.append(round(i / FPS, 1))
            opened, peak = False, 0.0
    return out


def check_episode(task_dir: str, g) -> dict:
    S = np.stack(g["observation.state"].values)
    A = np.stack(g["action"].values)
    E = np.stack(g["observation.end_pose"].values)
    deg = np.degrees(S[:, :6])
    grip = S[:, 6] * 1000
    speed = np.abs(np.diff(deg, axis=0)).max(1) * FPS
    moving = np.nonzero(speed > 2)[0]
    idle_end = (len(S) - 1 - moving[-1]) / FPS if len(moving) else len(S) / FPS
    lag = np.abs(np.degrees(A[:-5, :6] - S[5:, :6])).max(1)
    gap = float(np.diff(g["timestamp"].values).max() * 1000)
    cycles = grasp_cycles(grip)
    task = task_dir.rsplit("_p", 1)[0]
    flags = []
    if abs(deg[0, 1] - HOVER_J2_J3[0]) > 12 or abs(deg[0, 2] - HOVER_J2_J3[1]) > 12:
        flags.append("start")
    if grip[0] > 10:
        flags.append("grip0")
    if idle_end > 1.5:
        flags.append("idle")
    if np.percentile(lag, 95) > 25:
        flags.append("lag")
    if gap > 50:
        flags.append("gap")
    if task.startswith("push_"):
        if grip.max() > 20:
            flags.append("push-open")
    else:
        if not cycles:
            flags.append("noclose")
        if task.startswith("pick_") and grip[-1] < 15:
            flags.append("empty")
    return {
        "s": len(S) / FPS, "z0": E[0, 2] * 1000, "zmin": E[:, 2].min() * 1000,
        "zend": E[-1, 2] * 1000, "g0": grip[0], "gmax": grip.max(), "gend": grip[-1],
        "cycles": cycles, "idle": idle_end, "lag50": np.median(lag),
        "lag95": np.percentile(lag, 95), "gap": gap, "flags": flags,
    }


def sheet(path: str, ds, n_eps: int, out: str) -> None:
    import cv2

    rows = []
    for e in range(n_eps):
        a = int(ds.meta.episodes[e]["dataset_from_index"])
        b = int(ds.meta.episodes[e]["dataset_to_index"]) - 1
        img = lambda i, k: cv2.resize(  # noqa: E731
            (ds[i][f"observation.images.{k}"].permute(1, 2, 0).numpy() * 255).astype(np.uint8),
            (256, 192))
        tiles = [img(i, "cam_high") for i in np.linspace(a, b, 4).astype(int)]
        tiles.append(img(b, "cam_wrist"))
        row = np.concatenate(tiles, axis=1)[:, :, ::-1].copy()
        cv2.putText(row, f"{os.path.basename(path)} ep{e}", (5, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        rows.append(row)
    return rows


def main(argv=None) -> int:
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="demos/generalist")
    ap.add_argument("--sheets", help="write <task>.jpg image sheets here")
    ap.add_argument("--only", nargs="*", help="task names (e.g. push_cube) to check")
    args = ap.parse_args(argv)

    dirs = sorted(d for d in glob.glob(os.path.join(args.root, "*_p*"))
                  if glob.glob(os.path.join(d, "meta/episodes/chunk-*/file-*.parquet")))
    if args.only:
        dirs = [d for d in dirs if os.path.basename(d).rsplit("_p", 1)[0] in args.only]
    by_task: dict[str, list] = {}
    total, flagged = 0, 0
    print(f"{'run':28} ep  len   z0  zmin zend  grip0/max/end  closes        idle  lag50/95  gap  flags")
    for d in dirs:
        name = os.path.basename(d)
        tasks = list(pd.read_parquet(os.path.join(d, "meta/tasks.parquet")).index)
        df = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(d, "data/chunk-*/*.parquet"))))
        for e, g in df.groupby("episode_index"):
            r = check_episode(name, g)
            total += 1
            flagged += bool(r["flags"])
            print(f"{name:28} {e:2d} {r['s']:4.1f}s {r['z0']:4.0f} {r['zmin']:4.0f} {r['zend']:4.0f}"
                  f"  {r['g0']:3.0f}/{r['gmax']:3.0f}/{r['gend']:3.0f}  {str(r['cycles']):13.13} "
                  f"{r['idle']:4.1f}s {r['lag50']:4.1f}/{r['lag95']:4.1f} {r['gap']:3.0f}  "
                  f"{' '.join(r['flags']) or 'ok'}")
        print(f"{'':28}    task: {tasks}")
        by_task.setdefault(name.rsplit("_p", 1)[0], []).append(d)
    print(f"\n{total} episodes, {flagged} flagged")

    if args.sheets:
        import cv2
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        os.makedirs(args.sheets, exist_ok=True)
        for task, ds_dirs in by_task.items():
            rows = []
            for d in ds_dirs:
                ds = LeRobotDataset(f"local/{os.path.basename(d)}", root=d)
                rows += sheet(d, ds, ds.meta.total_episodes, args.sheets)
            out = os.path.join(args.sheets, f"{task}.jpg")
            cv2.imwrite(out, np.concatenate(rows, axis=0))
            print("sheet", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
