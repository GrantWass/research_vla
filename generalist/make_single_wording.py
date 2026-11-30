"""Copy a converted generalist dataset with one wording per task (run 4, TRAINING.md).

  ~/lerobot_robot_piper/.venv/bin/python generalist/make_single_wording.py \\
      demos/generalist_v2_pi05 demos/generalist_v2_1w_pi05

Data and videos are hardlinks (`cp -al`, no extra disk). Only meta/tasks.parquet and the
episodes' task lists are rewritten, as new files, so the source stays intact. Frames keep
their task_index; several indices then carry the same string. Train with
DATA=<dst without _pi05>: finetune_pi05.sh finds <DATA>_pi05/.convert_done and skips conversion.
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess

import pandas as pd

# each round-1 paraphrase -> the phrasing voice_agent sends (voice_agent.skills.to_policy)
CANON = {
    "grab the rubber duck": "pick up the yellow duck", "lift the duck": "pick up the yellow duck",
    "grab the orange": "pick up the orange", "lift the orange": "pick up the orange",
    "place the cube into the bowl": "put the rubik's cube in the bowl",
    "drop the rubik's cube in the bowl": "put the rubik's cube in the bowl",
    "place the squishy ball into the bowl": "put the blue needoh in the bowl",
    "drop the needoh in the bowl": "put the blue needoh in the bowl",
    "place the rubber duck into the bowl": "put the duck in the bowl",
    "drop the yellow duck in the bowl": "put the duck in the bowl",
    "remove the orange from the bowl": "take the orange out of the bowl",
    "get the orange out of the bowl": "take the orange out of the bowl",
    "place the blue needoh beside the orange": "put the needoh next to the orange",
    "move the needoh next to the orange": "put the needoh next to the orange",
    "place the orange beside the yellow duck": "put the orange next to the duck",
    "move the orange next to the duck": "put the orange next to the duck",
}


def make(src: str, dst: str) -> None:
    assert not os.path.exists(dst), dst
    subprocess.check_call(["cp", "-al", src, dst])
    t = pd.read_parquet(f"{src}/meta/tasks.parquet")
    missing = set(CANON) - set(t.index)
    assert not missing, missing
    t.index = [CANON.get(s, s) for s in t.index]
    os.remove(f"{dst}/meta/tasks.parquet")  # break the hardlink before writing
    t.to_parquet(f"{dst}/meta/tasks.parquet")
    for f in glob.glob(f"{dst}/meta/episodes/*/*.parquet"):
        e = pd.read_parquet(f)
        e["tasks"] = e["tasks"].map(lambda ts: [CANON.get(s, s) for s in ts])
        os.remove(f)
        e.to_parquet(f)
    print(len(t), "task rows,", t.index.nunique(), "distinct wordings")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src")
    ap.add_argument("dst")
    a = ap.parse_args()
    make(a.src, a.dst)


if __name__ == "__main__":
    main()
