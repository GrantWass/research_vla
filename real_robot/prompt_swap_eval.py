"""Does a checkpoint read the prompt? Swap it on recorded frames and compare.

For early frames of every episode (the arm near hover, so the scene alone
doesn't say what to do), predict the 50-step chunk three times:

  a0: true prompt, noise seed 0      a1: true prompt, seed 1
  c0: swapped prompt, seed 0 (same noise as a0, so a0 vs c0 differs only by text)

and report, in degrees over J1-J6:

  noise  mean |a0 - a1|  (what changes with no prompt change)
  swap   mean |a0 - c0|  (what the prompt change does)
  ratio  swap / noise    (~1: the prompt is ignored)
  true closer  % of frames where the true-prompt chunk is closer to the
               recorded one than the swapped-prompt chunk (50%: no grounding)
  cos gt  cosine between predicted and recorded joint displacement at t+50,
          true vs swapped prompt (push left/right should flip sign)

Swaps keep the primitive and change the object, or flip the direction
(push left <-> right, forward <-> back). Uses only trained phrasings.
--mode sibling swaps in another trained phrasing of the same task, --mode novel a
phrasing no run trained on (NOVEL); for both, ratio ~1 means the wording is read alike.

  ~/lerobot_robot_piper/.venv/bin/python -m real_robot.prompt_swap_eval \\
      --dataset demos/generalist_v1_pi05 \\
      --ckpt run1=outputs/<run1>/checkpoints/011124/pretrained_model_merged \\
      --ckpt run2=outputs/<run2>/checkpoints/011124/pretrained_model_merged \\
      --out outputs/generalist_v1_prompt_swap
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from .offline_eval import CAMERA_MAP, predict, sample_indices

FRACS = (0.02, 0.15, 0.3)
METRICS = ("noise", "swap", "err_true", "err_swap", "true_closer", "cos_true", "cos_swap")

# (keywords that identify the task's prompts, task name, swapped prompt)
SWAPS = [
    (("rubik's cube in", "cube into"), "cube_in_bowl", "put the duck in the bowl"),
    (("duck in the bowl", "rubber duck into", "yellow duck in"), "duck_in_bowl", "put the blue needoh in the bowl"),
    (("needoh in", "squishy ball into"), "needoh_in_bowl", "put the rubik's cube in the bowl"),
    (("needoh next to", "needoh beside"), "needoh_next_to_orange", "put the orange next to the duck"),
    (("orange next to", "orange beside"), "orange_next_to_duck", "put the needoh next to the orange"),
    (("orange out", "remove the orange"), "orange_out_of_bowl", "pick up the yellow duck"),
    (("pick up the yellow duck", "rubber duck", "lift the duck"), "pick_duck", "pick up the orange"),
    (("pick up the orange", "grab the orange", "lift the orange"), "pick_orange", "pick up the yellow duck"),
    (("bowl forward",), "push_bowl_fwd", "push the bowl back"),
    (("bowl back",), "push_bowl_back", "push the bowl forward"),
    (("cube left",), "push_cube_left", "push the rubik's cube right"),
    (("cube right",), "push_cube_right", "push the rubik's cube left"),
    # round 2 (generalist_v2): direction on new objects
    (("duck right",), "push_duck_right", "push the duck left"),
    (("duck left",), "push_duck_left", "push the duck right"),
    (("needoh right",), "push_needoh_right", "push the needoh left"),
    (("needoh left",), "push_needoh_left", "push the needoh right"),
]


# --mode novel: canonical (voice_agent) phrasing -> a paraphrase no run trained on
NOVEL = [
    (("rubik's cube in the bowl and then",), "stack_cube_duck", "put the rubik's cube into the bowl and then set the duck on top of it"),
    (("duck in the bowl and then",), "stack_duck_needoh", "put the duck into the bowl and then set the needoh on top of it"),
    (("needoh in the bowl and then",), "stack_needoh_cube", "put the needoh into the bowl and then set the rubik's cube on top of it"),
    (("rubik's cube in",), "cube_in_bowl", "move the rubik's cube into the bowl"),
    (("duck in the bowl",), "duck_in_bowl", "move the duck into the bowl"),
    (("needoh in",), "needoh_in_bowl", "move the blue needoh into the bowl"),
    (("needoh next to",), "needoh_next_to_orange", "put the needoh by the orange"),
    (("orange next to",), "orange_next_to_duck", "put the orange by the duck"),
    (("orange out",), "orange_out_of_bowl", "lift the orange out of the bowl"),
    (("pick up the yellow duck",), "pick_duck", "lift up the yellow duck"),
    (("pick up the orange",), "pick_orange", "lift up the orange"),
    (("bowl forward",), "push_bowl_fwd", "slide the bowl forward"),
    (("bowl back",), "push_bowl_back", "slide the bowl back"),
    (("cube left",), "push_cube_left", "slide the rubik's cube left"),
    (("cube right",), "push_cube_right", "slide the rubik's cube right"),
    (("cube forward",), "push_cube_fwd", "slide the rubik's cube forward"),
    (("duck right",), "push_duck_right", "slide the duck right"),
    (("duck left",), "push_duck_left", "slide the duck left"),
    (("duck forward",), "push_duck_fwd", "slide the duck forward"),
    (("needoh right",), "push_needoh_right", "slide the needoh right"),
    (("needoh left",), "push_needoh_left", "slide the needoh left"),
    (("put down the duck",), "putdown_duck", "place the duck on the table"),
    (("put down the rubik",), "putdown_cube", "place the rubik's cube on the table"),
    (("needoh down",), "putdown_needoh", "place the needoh on the table"),
    (("drop the orange",), "putdown_orange", "place the orange on the table"),
]

def siblings(tasks) -> dict[str, str]:
    """--mode sibling: each trained phrasing -> another trained phrasing of the same task.
    A model that reads the words should barely change (ratio ~1); one that memorized
    exact strings changes as much as under a real swap. Push tasks have one phrasing
    per direction, so they are left out."""
    groups: dict[str, list[str]] = {}
    for t in sorted(set(tasks)):
        groups.setdefault(swap_for(t)[0], []).append(t)
    return {t: g[(g.index(t) + 1) % len(g)] for g in groups.values() if len(g) > 1 for t in g}


def swap_for(task: str) -> tuple[str, str]:
    for keys, name, alt in SWAPS:
        if any(k in task for k in keys):
            return name, alt
    raise KeyError(task)


def frame_metrics(a0, a1, c0, gt, pad, state) -> dict:
    j = slice(0, 6)
    ok = ~pad
    deg = np.degrees
    err_t = deg(np.abs(a0[ok, j] - gt[ok, j])).mean()
    err_a = deg(np.abs(c0[ok, j] - gt[ok, j])).mean()
    last = np.flatnonzero(ok)[-1]

    def cos(p):
        d, g = p[last, j] - state[j], gt[last, j] - state[j]
        n = np.linalg.norm(d) * np.linalg.norm(g)
        return float(d @ g / n) if n > 1e-9 else 0.0

    return {"noise": float(deg(np.abs(a0[:, j] - a1[:, j])).mean()),
            "swap": float(deg(np.abs(a0[:, j] - c0[:, j])).mean()),
            "err_true": float(err_t), "err_swap": float(err_a), "true_closer": float(err_t < err_a),
            "cos_true": cos(a0), "cos_swap": cos(c0)}


def table(rows: dict[str, list[dict]]) -> list[str]:
    out = ["| group | frames | noise (deg) | swap (deg) | ratio | true closer | cos gt true / swap |",
           "|---|---|---|---|---|---|---|"]
    for g, ms in rows.items():
        m = {k: np.mean([x[k] for x in ms]) for k in METRICS}
        out.append(f"| {g} | {len(ms)} | {m['noise']:.2f} | {m['swap']:.2f} | {m['swap'] / max(m['noise'], 1e-9):.1f} | "
                   f"{100 * m['true_closer']:.0f}% | {m['cos_true']:.2f} / {m['cos_swap']:.2f} |")
    return out


def run(dataset, ckpts, out, fracs=FRACS, log=print, episodes=None, mode="swap") -> dict:
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from .lerobot_policy import LerobotPolicy

    os.makedirs(out, exist_ok=True)
    meta = LeRobotDataset(repo_id="local/eval", root=dataset, episodes=[0]).meta
    ds = LeRobotDataset(repo_id="local/eval", root=dataset,
                        delta_timestamps={"action": [i / meta.fps for i in range(50)]})
    ep_from = np.asarray(ds.meta.episodes["dataset_from_index"])
    ep_to = np.asarray(ds.meta.episodes["dataset_to_index"])
    idx = [x for x in sample_indices(ep_from, ep_to, fracs) if episodes is None or x[0] in episodes]
    items = [ds[i] for _, _, i in idx]
    if mode == "sibling":
        sib = siblings(it["task"] for it in items)
        keep = [k for k, it in enumerate(items) if it["task"] in sib]
        idx, items = [idx[k] for k in keep], [items[k] for k in keep]
    log(f"{len(items)} frames from {len({e for e, _, _ in idx})} episodes")

    results, lines = {}, [f"Prompt {mode}: {len(items)} frames (episode fractions {list(fracs)}), "
                          "J1-J6. See the module docstring for the columns.", ""]
    for name, path in ckpts:
        t0 = time.time()
        pol = LerobotPolicy(path, CAMERA_MAP)
        per = []
        for (ep, frac, _), it in zip(idx, items):
            task_name, alt = swap_for(it["task"])
            if mode == "sibling":
                alt = sib[it["task"]]
            a0 = predict(pol, it, 0)
            a1 = predict(pol, it, 1)
            c0 = predict(pol, {**it, "task": alt}, 0)
            m = frame_metrics(a0, a1, c0, it["action"].numpy(), it["action_is_pad"].numpy(),
                              it["observation.state"].numpy())
            per.append({"episode": int(ep), "frac": float(frac), "task": it["task"], "group": task_name,
                        "swap_prompt": alt, **m})
        log(f"[{name}] {3 * len(items)} chunks in {time.time() - t0:.0f} s")
        results[name] = per
        with open(os.path.join(out, "frames.json"), "w") as f:  # keep each model's frames as it finishes
            json.dump(results, f, indent=1)
        del pol
        torch.cuda.empty_cache()

        groups = {"all": per}
        for f in fracs:
            groups[f"frac {f}"] = [x for x in per if x["frac"] == f]
        for _, g, _ in SWAPS:
            groups[g] = [x for x in per if x["group"] == g]
        lines += [f"## {name}", ""] + table({k: v for k, v in groups.items() if v}) + [""]

    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(out, "frames.json"), "w") as f:
        json.dump(results, f, indent=1)
    log("\n".join(lines))
    return results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--ckpt", action="append", required=True, metavar="NAME=PATH")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fracs", default=",".join(map(str, FRACS)))
    ap.add_argument("--episodes", help="only these, comma-separated or a range like 64-79")
    ap.add_argument("--mode", choices=["swap", "sibling", "novel"], default="swap",
                    help="sibling: another trained phrasing of the same task (control); "
                         "novel: a phrasing no run trained on (NOVEL; use on generalist_v2_1w_pi05)")
    a = ap.parse_args(argv)
    ckpts = [tuple(c.split("=", 1)) for c in a.ckpt]
    if a.mode == "novel":
        SWAPS[:] = NOVEL  # same machinery: the "swap" prompt is a never-seen paraphrase
    eps = None
    if a.episodes:
        eps = set()
        for part in a.episodes.split(","):
            lo, _, hi = part.partition("-")
            eps.update(range(int(lo), int(hi or lo) + 1))
    run(a.dataset, ckpts, a.out, tuple(float(x) for x in a.fracs.split(",")),
        log=lambda m: print(m, flush=True), episodes=eps, mode=a.mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
