"""Blind live A/B of two generalist checkpoints, one subtask per trial.

  PY=~/lerobot_robot_piper/.venv/bin/python
  $PY generalist/ab_trial.py init SESSION [--arms run3_run4|steps|partial]  # hidden A/B mapping + trial plan
  $PY generalist/ab_trial.py next SESSION          # what the next trial is, how to set the scene
  $PY generalist/ab_trial.py run SESSION [--dry]   # hover, snapshot, run it, snapshot, log
  $PY generalist/ab_trial.py grade SESSION ID OUTCOME [NOTE]   # success|partial|fail|unsafe
  $PY generalist/ab_trial.py redo SESSION ID      # repeat a trial as a new id (original stays logged)
  $PY generalist/ab_trial.py status SESSION
  $PY generalist/ab_trial.py reveal SESSION        # only once every trial is graded

Each prompt is a pair: both models run it on the same layout, in random order.
The first trial of a pair sets the layout (its before photo is the reference);
the second restores it. Trials run exactly as voice_agent runs subtasks
(real_robot.subtask_run, piper_1_banana.json, async, execute 8, blend 4,
2 Hz smoothing, noise seed 0, speed 1, 900 steps), against two policy servers
on their own sockets. Output only names A/B; run logs go to files.

Files in generalist/trials/SESSION/ (CSVs are append-only):
  mapping.json (hidden: label -> model), plan.json, trials.csv, grades.csv,
  NNN_<label>/ before/, after/, run/ (runner log dir), run.log
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PY = os.path.expanduser("~/lerobot_robot_piper/.venv/bin/python")
CONFIG = "real_robot/configs/piper_1_banana.json"
SOCK_DIR = os.path.expanduser("~/.cache/real_robot")
MODELS = {
    "run1": {"ckpt": "outputs/generalist_v1_rel_lora32_2ep_20261122-2237/checkpoints/011124/pretrained_model_merged",
             "sock": os.path.join(SOCK_DIR, "gen_run1.sock"),
             "about": "LoRA r32 from richardshkim/pi05_piper_banana_v2_full"},
    "run2": {"ckpt": "outputs/generalist_v1_frombase_rel_lora32_2ep_20261123-1032/checkpoints/011124/pretrained_model_merged",
             "sock": os.path.join(SOCK_DIR, "gen_run2.sock"),
             "about": "LoRA r32 from lerobot/pi05_base"},
}
PROMPTS = [  # (prompt, kind, layout hint)
    ("put the duck in the bowl", "trained", "duck + bowl + 2 other objects"),
    ("pick up the orange", "trained", "orange + 2 other objects"),
    ("push the rubik's cube left", "trained", "cube in the middle, room on both sides"),
    ("put the orange in the bowl", "heldout", "orange + bowl + 2 other objects"),
    ("pick up the needoh", "heldout", "needoh + 2 other objects"),
    ("take the duck out of the bowl", "heldout", "duck inside the bowl + 2 other objects"),
]
RUN3 = "outputs/generalist_v2_rel_lora32_2ep_20261124-2008/checkpoints/015332/pretrained_model_merged"
RUN4 = "outputs/generalist_v2_1w_rel_lora32_2ep_20261126-1810/checkpoints/015332/pretrained_model_merged"
S = lambda name: os.path.join(SOCK_DIR, name)  # noqa: E731
# Round-2 prompts as voice_agent sends them (skills.to_policy of the planner's prompt). Layout hints include the known
# weak spots: push direction from one layout, duck next to the orange.
PROMPTS_R2 = [
    ("put the duck in the bowl", "round1", "duck + bowl + 2 other objects"),
    ("pick up the yellow duck", "round1", "duck with the orange right next to it + 1 other object"),
    ("take the orange out of the bowl", "round1", "orange inside the bowl + 2 other objects"),
    ("push the rubik's cube left", "round1", "cube in the middle, room on both sides"),
    ("push the rubik's cube right", "round1", "SAME layout as the push-left pair"),
    ("push the duck left", "round2", "duck in the middle, room on both sides"),
    ("put the duck in the bowl and then put the needoh on top of it", "round2", "duck + needoh + bowl, apart"),
    ("put the orange in the bowl", "heldout", "orange + bowl + 2 other objects"),
]
# --arms presets for init (generalist/ARM_TESTS.md). Each arm is a policy server socket; start the servers first.
ARMSETS = {
    "run1_run2": {"models": MODELS, "prompts": PROMPTS},
    "run3_run4": {"prompts": PROMPTS_R2, "models": {
        "run3": {"ckpt": RUN3, "sock": S("generalist.sock"), "about": "rounds 1+2, 41 wordings"},
        "run4": {"ckpt": RUN4, "sock": S("gen_run4.sock"), "about": "rounds 1+2, one wording per task"}}},
    "steps": {"prompts": PROMPTS_R2, "models": {
        "steps10": {"ckpt": RUN3, "sock": S("generalist.sock"), "about": "run 3, 10 denoising steps (compiled)"},
        "steps3": {"ckpt": RUN3, "sock": S("gen_steps3.sock"), "about": "run 3, 3 denoising steps (compiled)"}}},
    "partial": {"prompts": PROMPTS_R2, "models": {
        "full3": {"ckpt": RUN3, "sock": S("gen_steps3.sock"), "about": "run 3, 3 steps, every call full"},
        "partial3": {"ckpt": RUN3, "sock": S("gen_partial_proxy.sock"),
                     "about": "run 3, 3 steps, skip_proxy --partial -> partial_policy (judge picks partial calls)"}}},
}
OUTCOMES = ("success", "partial", "fail", "unsafe")
TRIAL_FIELDS = ["id", "time", "label", "pair", "prompt", "kind", "status", "left_hover", "steps",
                "max_dev_deg", "limit_clips", "rate_clips", "safety_events", "rc", "dir"]


def sdir(session):
    return os.path.join(HERE, "trials", session)


def load(session, name):
    return json.load(open(os.path.join(sdir(session), name)))


def rows(session, name):
    p = os.path.join(sdir(session), name)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def append(session, name, row, fields):
    p = os.path.join(sdir(session), name)
    new = not os.path.exists(p)
    with open(p, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow(row)


def arms(session):
    """The session's arm set (saved by init --arms); sessions made before presets used MODELS/PROMPTS."""
    p = os.path.join(sdir(session), "arms.json")
    return json.load(open(p)) if os.path.exists(p) else {"models": MODELS, "prompts": PROMPTS}


def max_steps_for(prompt):
    """voice_agent's per-skill caps (skills.MAX_STEPS): most round-2 skills don't end at the hover."""
    if " and then " in prompt:
        return 2400
    if prompt.startswith("push "):
        return 1050
    return 900


def init(a):
    d = sdir(a.session)
    if os.path.exists(d):
        raise SystemExit(f"{d} exists: pick a new session name")
    preset = ARMSETS[a.arms]
    MODELS_, PROMPTS_ = preset["models"], preset["prompts"]
    missing = [m for m, v in MODELS_.items() if not os.path.exists(v["sock"])]
    if missing:
        print(f"warning: no server yet for {missing} (start them before `run`)")
    os.makedirs(d)
    json.dump({"preset": a.arms, "models": MODELS_, "prompts": PROMPTS_}, open(os.path.join(d, "arms.json"), "w"), indent=1)
    rng = random.Random()
    models = list(MODELS_)
    rng.shuffle(models)
    mapping = {"A": models[0], "B": models[1]}
    plan, n = [], 0
    for pair, (prompt, kind, hint) in enumerate(PROMPTS_, 1):
        order = ["A", "B"]
        rng.shuffle(order)
        for k, label in enumerate(order):
            n += 1
            plan.append({"id": n, "pair": pair, "prompt": prompt, "kind": kind, "label": label,
                         "layout": hint if k == 0 else f"restore pair {pair}'s layout (photo of trial {n - 1})"})
    json.dump(mapping, open(os.path.join(d, "mapping.json"), "w"))
    json.dump({"created": time.strftime("%Y-%m-%d %H:%M"), "trials": plan,
               "models": {m: {k: v for k, v in MODELS_[m].items() if k != "sock"} for m in MODELS_}},
              open(os.path.join(d, "plan.json"), "w"), indent=1)
    print(f"session {a.session} ({a.arms}): {len(plan)} trials ({len(PROMPTS_)} prompts x A/B, order randomized); mapping hidden")
    return 0


def next_trial(session, want=None):
    done = {int(r["id"]) for r in rows(session, "trials.csv")}
    todo = [t for t in load(session, "plan.json")["trials"] if t["id"] not in done]
    if want is not None:
        todo = [t for t in todo if t["id"] == want]
    return todo[0] if todo else None


def redo(a):
    """Add a repeat of trial ID to the plan (new id, same prompt and model); the original stays logged."""
    p = os.path.join(sdir(a.session), "plan.json")
    plan = json.load(open(p))
    src = next((t for t in plan["trials"] if t["id"] == a.id), None)
    if src is None:
        raise SystemExit(f"no trial {a.id}")
    new = dict(src, id=max(t["id"] for t in plan["trials"]) + 1, redo_of=a.id,
               layout=f"restore trial {a.id}'s layout (its before photo)")
    plan["trials"].append(new)
    json.dump(plan, open(p, "w"), indent=1)
    print(f"trial {new['id']}: repeat of trial {a.id} (model {new['label']}, \"{new['prompt']}\"); "
          f"run it with: run {a.session} --id {new['id']}")
    return 0


def show_next(a):
    t = next_trial(a.session)
    if t is None:
        print("all trials run; grade them, then reveal")
        return 0
    print(f"next: trial {t['id']} (pair {t['pair']}, {t['kind']}), model {t['label']}: \"{t['prompt']}\"")
    print(f"  scene: {t['layout']}")
    return 0


def tagged(text, tag):
    for line in text.splitlines():
        if line.startswith(tag + " "):
            return json.loads(line[len(tag) + 1:])
    return None


def hover_first(log):
    sys.path.insert(0, REPO)
    from real_robot.cameras import NoCameras
    from real_robot.config import load_config
    from real_robot.piper import PiperBackend

    arm = PiperBackend(load_config(os.path.join(REPO, CONFIG)), cameras=NoCameras())
    arm.connect(enable=False)
    time.sleep(0.3)
    arm.check_motors(log=log)
    arm.enable()
    arm.hover(log=lambda *x: None)  # staged: J2/J3 first when rising, wrist first when lowering
    arm.close()


def run(a):
    t = next_trial(a.session, a.id)
    if t is None:
        print("all trials run")
        return 0
    mapping = load(a.session, "mapping.json")
    m = arms(a.session)["models"][mapping[t["label"]]]
    if not os.path.exists(m["sock"]):
        raise SystemExit(f"model {t['label']}'s policy server is not running (socket missing)")
    config = a.config or CONFIG
    tdir = os.path.join(sdir(a.session), f"{t['id']:03d}_{t['label']}"
                        + (time.strftime("_dry%H%M%S") if a.dry else ""))
    os.makedirs(tdir, exist_ok=False)
    open(os.path.join(tdir, "config.txt"), "w").write(config + "\n")
    print(f"trial {t['id']}: model {t['label']}, \"{t['prompt']}\"{' (dry run)' if a.dry else ''}")
    if not a.dry:
        print("  moving the arm to the hover")
        hover_first(print)
    for phase in ("before",):
        out = subprocess.run([PY, "-m", "real_robot.snapshot", "--config", CONFIG, "--out", os.path.join(tdir, phase)],
                             cwd=REPO, capture_output=True, text=True)
        snap = tagged(out.stdout, "SNAPSHOT")
        print(f"  {phase} snapshot: {'ok' if snap else 'FAILED'}"
              + (f", hover dev {snap.get('hover_dev_deg')}" if snap and 'hover_dev_deg' in snap else ""))
    argv = [PY, "-m", "real_robot.subtask_run", "--backend", "piper", "--config", config,
            "--lerobot", m["ckpt"], "--base-offset-deg", "90", "--noise-seed", "0", "--end-pose-state",
            "--camera-map", "cam_high:base,cam_wrist:wrist", "--policy-server", m["sock"],
            "--instruction", t["prompt"], "--max-steps", str(max_steps_for(t["prompt"])), "--execute-steps", "8", "--speed", "1.0",
            "--async", "--blend-steps", "4", "--smooth-hz", "2", "--log-dir", os.path.join(tdir, "run")]
    if not a.dry:
        argv += ["--live", "--yes"]
    with open(os.path.join(tdir, "run.log"), "w") as log:
        proc = subprocess.run(argv, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        log.write(proc.stdout)
    res = tagged(proc.stdout, "SUBTASK_RESULT") or {}
    summary = None  # runner's final json.dumps(summary, indent=2): last "{" line to the next "}" line
    lines = proc.stdout.splitlines()
    starts = [i for i, ln in enumerate(lines) if ln == "{"]
    if starts:
        end = next((j for j in range(starts[-1], len(lines)) if lines[j] == "}"), None)
        if end is not None:
            try:
                summary = json.loads("\n".join(lines[starts[-1]:end + 1]))
            except ValueError:
                pass
    safety = (summary or {}).get("safety", {})
    out = subprocess.run([PY, "-m", "real_robot.snapshot", "--config", CONFIG, "--out", os.path.join(tdir, "after")],
                         cwd=REPO, capture_output=True, text=True)
    row = {"id": t["id"], "time": time.strftime("%Y-%m-%d %H:%M:%S"), "label": t["label"], "pair": t["pair"],
           "prompt": t["prompt"], "kind": t["kind"] + ("-dry" if a.dry else ""), "status": res.get("status"),
           "left_hover": res.get("left_hover"), "steps": res.get("steps", (summary or {}).get("steps")),
           "max_dev_deg": res.get("max_dev_deg"), "limit_clips": safety.get("limit_clips"),
           "rate_clips": safety.get("rate_clips"), "safety_events": len(safety.get("events", []) or []),
           "rc": proc.returncode, "dir": os.path.relpath(tdir, REPO)}
    if not a.dry:
        append(a.session, "trials.csv", row, TRIAL_FIELDS)
    print(f"  result: {row['status']}, steps {row['steps']}, left hover {row['left_hover']}, "
          f"limit clips {row['limit_clips']}, jump clamps {safety.get('jump_clamps', 0)}, "
          f"safety events {row['safety_events']}, rc {row['rc']}"
          + ("" if config == CONFIG else f", config {os.path.basename(config)}"))
    print(f"  photos: {os.path.relpath(tdir, REPO)}/before, after; log run.log")
    if a.dry:
        print("  dry run: not logged; its folder is kept for inspection")
    return 0 if proc.returncode == 0 else 2


def grade(a):
    if a.outcome not in OUTCOMES:
        raise SystemExit(f"outcome must be one of {OUTCOMES}")
    if not any(int(r["id"]) == a.id for r in rows(a.session, "trials.csv")):
        raise SystemExit(f"trial {a.id} has not run")
    append(a.session, "grades.csv", {"id": a.id, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                     "outcome": a.outcome, "note": a.note or ""},
           ["id", "time", "outcome", "note"])
    print(f"trial {a.id}: {a.outcome}")
    return 0


def latest_grades(session):
    return {int(r["id"]): r for r in rows(session, "grades.csv")}  # a later row corrects an earlier one


def status(a):
    g = latest_grades(a.session)
    for r in rows(a.session, "trials.csv"):
        gr = g.get(int(r["id"]))
        print(f"{r['id']:>3} {r['label']} pair {r['pair']} {r['kind']:8} {r['prompt']:32} {r['status']:8} "
              f"-> {gr['outcome'] if gr else 'UNGRADED'} {gr['note'] if gr else ''}")
    return show_next(a)


def reveal(a):
    trials = rows(a.session, "trials.csv")
    g = latest_grades(a.session)
    missing = [r["id"] for r in trials if int(r["id"]) not in g]
    if missing or next_trial(a.session):
        raise SystemExit(f"grade every trial first (ungraded: {missing}; unrun trials left: {bool(next_trial(a.session))})")
    mapping = load(a.session, "mapping.json")
    score = {"success": 1.0, "partial": 0.5, "fail": 0.0, "unsafe": 0.0}
    M = arms(a.session)["models"]
    print("mapping:", ", ".join(f"{k} = {v} ({M[v]['about']})" for k, v in sorted(mapping.items())))
    for label in ("A", "B"):
        mine = [r for r in trials if r["label"] == label]
        for kind in sorted({r["kind"] for r in trials}):
            k = [r for r in mine if r["kind"] == kind]
            s = sum(score[g[int(r['id'])]["outcome"]] for r in k)
            print(f"  {label} {mapping[label]} {kind:8}: {s:.1f} / {len(k)}  "
                  f"({', '.join(g[int(r['id'])]['outcome'] for r in k)})")
        unsafe = sum(g[int(r["id"])]["outcome"] == "unsafe" for r in mine)
        done = sum(r["status"] == "done" for r in mine)
        print(f"  {label} {mapping[label]} unsafe {unsafe}, stopped at hover {done}/{len(mine)}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("next", "status", "reveal"):
        sub.add_parser(c).add_argument("session")
    it = sub.add_parser("init")
    it.add_argument("session")
    it.add_argument("--arms", default="run1_run2", choices=sorted(ARMSETS), help="which two policies to compare")
    r = sub.add_parser("run")
    r.add_argument("session")
    r.add_argument("--dry", action="store_true", help="no motion: runner without --live, not logged")
    r.add_argument("--id", type=int, help="run this planned trial instead of the next one")
    r.add_argument("--config", help=f"robot config (default {CONFIG}); e.g. piper_1_clamp.json caps jumps "
                                    "over abort_delta instead of aborting. Saved in the trial's config.txt")
    rd = sub.add_parser("redo")
    rd.add_argument("session")
    rd.add_argument("id", type=int)
    gr = sub.add_parser("grade")
    gr.add_argument("session")
    gr.add_argument("id", type=int)
    gr.add_argument("outcome")
    gr.add_argument("note", nargs="?")
    a = ap.parse_args(argv)
    return {"init": init, "next": show_next, "run": run, "grade": grade, "status": status, "redo": redo,
            "reveal": reveal}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
