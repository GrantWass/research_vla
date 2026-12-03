"""The prompts the planner may send to pi0.5: the generalist skills of rounds 1
and 2 (generalist/README.md, demos/generalist2/plan.txt) over the five objects,
phrased like the training data. Round 2 (run 3 onward) adds pushes of the duck and
needoh, put down, put in the bowl right after a pick, and two-object stacks.

Every subtask the planner returns must be one of PROMPTS (the planner's output
schema enforces it). TRAINED holds the phrasings actually recorded; any other
prompt is a combination the model never saw (e.g. the held-out "put the orange
in the bowl"), so the agent flags it before running.
"""
from __future__ import annotations

# canonical name -> what Claude is told the object looks like
OBJECTS = {
    "duck": "yellow rubber duck",
    "orange": "an orange (the fruit)",
    "rubik's cube": "Rubik's cube",
    "blue needoh": "blue NeeDoh: a translucent blue squishy cube (the user may say blue squishy or blue cube; a plain \"cube\" is the Rubik's cube)",
    "bowl": "light-blue bowl",
}
MOVABLE = [o for o in OBJECTS if o != "bowl"]
DIRECTIONS = ["left", "right", "forward", "back"]

SKILLS = {
    "pick": "pick up the {obj} (ends holding it above the table)",
    "in_bowl": "put the {obj} in the bowl (from the table, or right after picking it up)",
    "out_of_bowl": "take the {obj} out of the bowl (ends holding it)",
    "put_down": "put down the {obj} (only right after picking it up or taking it out of the bowl)",
    "push": "push the {obj} {dir}",
    "next_to": "put the {obj} next to the {ref}",
    "stack": "put the {obj} in the bowl and then put the {top} on top of it (one skill, two objects)",
}

# Per-skill --max-steps (30 Hz). Most round-2 push, put-down and stack demos end away from
# the hover, so the hover stop rarely ends them (real_robot.hover_replay on generalist_v2:
# 11/12 pushes, 3/6 put-downs, 5/8 stacks never fire) and the run lasts until the cap.
# Caps ~1.5x the longest demo (live runs took ~1.5x the demo median, A/B 2026-11-24).
MAX_STEPS = {"push": 1050, "put_down": 900, "stack": 2400}


def all_prompts() -> list[str]:
    out = []
    out += [f"pick up the {o}" for o in MOVABLE]
    out += [f"put the {o} in the bowl" for o in MOVABLE]
    out += [f"take the {o} out of the bowl" for o in MOVABLE]
    out += [f"push the {o} {d}" for o in OBJECTS for d in DIRECTIONS]
    out += [f"put the {o} next to the {r}" for o in MOVABLE for r in OBJECTS if r != o]
    out += [f"put down the {o}" for o in MOVABLE]
    out += [f"put the {o} in the bowl and then put the {t} on top of it"
            for o in MOVABLE for t in MOVABLE if t != o]
    return out


def kind(prompt: str) -> str:
    """Which SKILLS entry a prompt belongs to."""
    if " and then " in prompt:
        return "stack"
    for k, pre in [("put_down", "put down the "), ("pick", "pick up the "), ("push", "push the "),
                   ("out_of_bowl", "take the ")]:
        if prompt.startswith(pre):
            return k
    return "next_to" if " next to " in prompt else "in_bowl"


def max_steps(prompt: str) -> int | None:
    return MAX_STEPS.get(kind(prompt))


def may_start_holding(prompt: str, prev: str | None) -> bool:
    """Round 2 recorded put down and put-in-bowl starting with the object in the gripper
    (after a pick or take-out of that object). Every other skill starts empty-handed.
    prev is the previous subtask in this command (None: the first one). A retry of a
    put-in-bowl that still holds the object is not allowed (2026-11-24: it never lets go)."""
    k = kind(prompt)
    if k == "put_down":
        return True
    if k == "in_bowl":
        if prev is None:  # first subtask of a command, arm already holding: the planner chose it
            return True
        obj = prompt[len("put the "):-len(" in the bowl")]
        return prev in (f"pick up the {obj}", f"take the {obj} out of the bowl")
    return False


# Which skills the loaded checkpoint was trained on: VOICE_SKILLS in rig.env (or the environment),
# comma-separated SKILLS keys, e.g. "in_bowl,out_of_bowl,next_to" for run 6 (no push demos).
# Unset or "all": every skill (runs 1-4).
def enabled_skills() -> list[str]:
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from real_robot.rig import setting

    raw = setting("VOICE_SKILLS", "all").strip()
    if raw in ("", "all"):
        return list(SKILLS)
    keys = [k.strip() for k in raw.split(",") if k.strip()]
    bad = [k for k in keys if k not in SKILLS]
    if bad:
        raise ValueError(f"VOICE_SKILLS has unknown skills {bad}; known: {list(SKILLS)}")
    return keys


ENABLED = enabled_skills()
SKILLS = {k: v for k, v in SKILLS.items() if k in ENABLED}
PROMPTS = [p for p in all_prompts() if kind(p) in ENABLED]

# Shown at startup ("Try: ..."): one per enabled skill, in this order.
_EXAMPLE_BY_SKILL = {
    "in_bowl": "put the duck in the bowl",
    "out_of_bowl": "take the orange out of the bowl",
    "next_to": "put the duck next to the rubik's cube",
    "pick": "pick up the duck",
    "push": "push the rubik's cube left",
    "put_down": "put down the duck",
    "stack": "put the duck in the bowl and then put the blue needoh on top of it",
}
EXAMPLES = [e for k, e in _EXAMPLE_BY_SKILL.items() if k in ENABLED][:3]

# demos/generalist_v1 instructions (28), exactly as recorded
TRAINED = {
    "pick up the yellow duck", "grab the rubber duck", "lift the duck",
    "pick up the orange", "grab the orange", "lift the orange",
    "put the rubik's cube in the bowl", "place the cube into the bowl",
    "drop the rubik's cube in the bowl",
    "put the blue needoh in the bowl", "place the squishy ball into the bowl",
    "drop the needoh in the bowl",
    "put the duck in the bowl", "place the rubber duck into the bowl",
    "drop the yellow duck in the bowl",
    "take the orange out of the bowl", "remove the orange from the bowl",
    "get the orange out of the bowl",
    "push the rubik's cube left", "push the rubik's cube right",
    "push the bowl forward", "push the bowl back",
    "put the needoh next to the orange", "place the blue needoh beside the orange",
    "move the needoh next to the orange",
    "put the orange next to the duck", "place the orange beside the yellow duck",
    "move the orange next to the duck",
    # demos/generalist2 (round 2, run 3 onward)
    "push the duck right", "push the duck left", "push the duck forward",
    "push the needoh right", "push the needoh left", "push the rubik's cube forward",
    "put down the rubik's cube", "put down the duck", "set the needoh down on the table",
    "drop the orange",
    "put the duck in the bowl and then put the needoh on top of it",
    "put the needoh in the bowl and then put the rubik's cube on top of it",
    "put the rubik's cube in the bowl and then put the duck on top of it",
    # demos/generalist_v3_pi05 (run 6, no pushes), phrasings not recorded before
    "pick up the rubik's cube", "pick up the blue needoh", "put the orange in the bowl",
    "take the rubik's cube out of the bowl", "take the duck out of the bowl",
    "take the blue needoh out of the bowl",
    "put the rubik's cube next to the orange", "put the orange next to the rubik's cube",
    "put the duck next to the orange", "put the duck next to the rubik's cube",
    "put the orange next to the blue needoh", "put the blue needoh next to the duck",
    "put the blue needoh next to the rubik's cube", "put the rubik's cube next to the duck",
    "put the rubik's cube next to the blue needoh", "put the duck next to the blue needoh",
}

# planner prompt -> the recorded phrasing to send instead, where one exists
TO_TRAINED = {
    "pick up the duck": "pick up the yellow duck",
    "put the blue needoh next to the orange": "put the needoh next to the orange",
    "push the blue needoh right": "push the needoh right",
    "push the blue needoh left": "push the needoh left",
    # offline (outputs/putdown_wording/, run 3): "put down the blue needoh" moves the chunk 2.1x
    # noise vs the recorded phrasing, "put down the orange" 1.2x; send the recorded ones
    "put down the blue needoh": "set the needoh down on the table",
    "put down the orange": "drop the orange",
    "put the duck in the bowl and then put the blue needoh on top of it":
        "put the duck in the bowl and then put the needoh on top of it",
    "put the blue needoh in the bowl and then put the rubik's cube on top of it":
        "put the needoh in the bowl and then put the rubik's cube on top of it",
}


def to_policy(prompt: str) -> str:
    """The instruction actually sent to pi0.5 for a planner prompt."""
    return TO_TRAINED.get(prompt, prompt)


def is_trained(prompt: str) -> bool:
    return to_policy(prompt) in TRAINED


def describe() -> str:
    """Skill list for the planner's system prompt."""
    lines = ["Objects (use these exact names):"]
    lines += [f"- {k}: {v}" for k, v in OBJECTS.items()]
    lines.append("\nSkills (each is one pi0.5 run; the arm starts and ends at a hover pose):")
    lines += [f"- {v}" for v in SKILLS.values()]
    lines.append("\nDirections, as recorded: in the top-camera image, 'left' moves an object "
                 "toward the bottom of the image and 'right' toward the top; 'forward' is "
                 "away from the arm and 'back' toward it.")
    lines.append("\nRecorded in training (most reliable):")
    lines += [f"- {p}" for p in PROMPTS if is_trained(p)]
    return "\n".join(lines)
