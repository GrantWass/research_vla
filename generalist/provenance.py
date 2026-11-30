"""Write generalist/provenance/<name>.json: what produced a generalist dataset.

  ~/lerobot_robot_piper/.venv/bin/python generalist/provenance.py \\
      --runs demos/generalist --merged demos/generalist_v1 --converted demos/generalist_v1_pi05

Records the git commit plus a hash of the uncommitted diff (and the files it
touches), hashes of the arm configs, the hover / park constants, every source
run (episodes, frames, instruction, last write), and episode / frame counts of
the merged and converted datasets. Re-run after any change; it never edits an
existing file (pass a new --name).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import subprocess
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = ["piper.json", "piper_1.json", "piper_2.json", "piper_1_banana.json"]


def sh(*cmd) -> str:
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True).stdout


def sha(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def dataset_stats(root: str) -> dict:
    import pandas as pd

    info = json.load(open(os.path.join(root, "meta/info.json")))
    tasks = list(pd.read_parquet(os.path.join(root, "meta/tasks.parquet")).index)
    return {"path": root, "episodes": info["total_episodes"], "frames": info["total_frames"],
            "fps": info["fps"], "features": sorted(info["features"]), "instructions": len(tasks),
            "last_write": time.strftime("%Y-%m-%d %H:%M", time.localtime(
                os.path.getmtime(os.path.join(root, "meta/info.json"))))}


def main(argv=None) -> int:
    import numpy as np
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="demos/generalist")
    ap.add_argument("--merged", default="demos/generalist_v1")
    ap.add_argument("--converted", default="demos/generalist_v1_pi05")
    ap.add_argument("--name", default="generalist_v1")
    args = ap.parse_args(argv)
    out = os.path.join(REPO, "generalist/provenance", f"{args.name}.json")
    if os.path.exists(out):
        raise SystemExit(f"{out} exists: pass a new --name")

    from real_robot.piper import HOVER_J2_TO_J6, PARK_J2_TO_J6
    from real_robot.config import load_config

    diff = sh("git", "diff", "HEAD")
    runs = []
    for d in sorted(glob.glob(os.path.join(args.runs, "*_p*"))):
        if not glob.glob(os.path.join(d, "meta/episodes/chunk-*/file-*.parquet")):
            continue
        s = dataset_stats(d)
        runs.append({"run": os.path.basename(d), "episodes": s["episodes"], "frames": s["frames"],
                     "instruction": list(pd.read_parquet(os.path.join(d, "meta/tasks.parquet")).index)[0],
                     "last_write": s["last_write"]})
    rec = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git": {"commit": sh("git", "rev-parse", "HEAD").strip(),
                "branch": sh("git", "rev-parse", "--abbrev-ref", "HEAD").strip(),
                "dirty_diff_sha256": hashlib.sha256(diff.encode()).hexdigest()[:16],
                "dirty_files": sh("git", "diff", "HEAD", "--name-only").split()},
        "configs": {c: sha(os.path.join(REPO, "real_robot/configs", c)) for c in CONFIGS},
        "rig": {
            "firmware": "S-V1.9-1 (both arms)",
            "leader": "can_piper2 (far arm, handle fitted)", "follower": "can_piper1 (close arm, recorded)",
            "cameras": load_config(os.path.join(REPO, "real_robot/configs/piper_1.json")).cameras,
            "hover_j2_to_j6_deg": np.degrees(HOVER_J2_TO_J6).round(2).tolist(),
            "park_j2_to_j6_deg": np.degrees(PARK_J2_TO_J6).round(2).tolist(),
            "far_arm_park_j5_deg": round(float(np.degrees(load_config(
                os.path.join(REPO, "real_robot/configs/piper_2.json")).park_j5)), 2),
        },
        "runs": runs,
        "totals": {"runs": len(runs), "episodes": sum(r["episodes"] for r in runs),
                   "frames": sum(r["frames"] for r in runs)},
        "merged": dataset_stats(args.merged) if os.path.isdir(args.merged) else None,
        "converted": dataset_stats(args.converted) if os.path.isdir(args.converted) else None,
        "conversion": {"command": f"python -m real_robot.convert_dataset {args.merged} {args.converted}",
                       "config": "real_robot/configs/piper_1_banana.json", "base_offset_deg": 90.0,
                       "trim": "0.5 s before first leader motion .. 1.0 s after last"},
    }
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(rec, f, indent=1)
    print(out, rec["totals"], "merged", (rec["merged"] or {}).get("frames"),
          "converted", (rec["converted"] or {}).get("frames"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
