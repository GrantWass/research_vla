# Generalist Piper dataset: first 80 demos

Goal: a pi0.5 fine-tune that does basic manipulation (pick, place in, take
out, push, place next to) on whatever object it is told, not one memorised
task. This is the first recording round: 10 tasks x 8 demos with five
objects, plus held-out prompts that measure generalisation.

## Why other robots' data still helps

Public datasets (OXE, DROID, BridgeData) use Franka, WidowX, UR5 and others,
not the Piper. Nothing maps their joints onto ours:

- openpi pads every robot's state and action to 32 dims. On the Piper, dims
  0-6 are 6 joints + gripper and the rest are zero. On a Franka, dim 0 is a
  different joint. The dims are never reconciled across robots.
- There is no robot-ID token. The model infers the embodiment from the camera
  images (arm appearance, viewpoint), the state vector, and per-dataset
  normalisation stats.
- What transfers is everything that is not joint angles: what objects are,
  what "push it left" means, where the gripper should go, approach, then
  grasp, then lift.

`pi05_base` was already pretrained on OXE, DROID and Physical Intelligence's
multi-robot data, so fine-tuning from it brings that knowledge for free. Our
demos teach the last step: these intents in Piper joint space with our
cameras. Co-training with a DROID slice (~20-30% of each batch) is a later
option, only if held-out scores show forgetting. openpi fine-tune configs
take one LeRobot dataset, so mixing needs custom data-loader work.

Diversity beats volume. 80 varied demos teach more than 300 repeats of one
layout.

## Objects

yellow rubber duck, bowl, rubik's cube, blue NeeDoh (squishy ball), orange.
Check the cube fits in the bowl before recording.

## The 10 tasks (8 demos each)

| # | Task dir | Primitive | Phrasings (rotate: 3 / 3 / 2 demos) | Teaches |
|---|---|---|---|---|
| 1 | `pick_duck` | pick | pick up the yellow duck · grab the rubber duck · lift the duck | grasp on an irregular shape |
| 2 | `pick_orange` | pick | pick up the orange · grab the orange · lift the orange | round object that rolls |
| 3 | `cube_in_bowl` | place in | put the rubik's cube in the bowl · place the cube into the bowl · drop the rubik's cube in the bowl | container placement, hard edges |
| 4 | `needoh_in_bowl` | place in | put the blue needoh in the bowl · place the squishy ball into the bowl · drop the needoh in the bowl | soft, deformable grasp |
| 5 | `duck_in_bowl` | place in | put the duck in the bowl · place the rubber duck into the bowl · drop the yellow duck in the bowl | same goal as 3-4, different object |
| 6 | `orange_out_of_bowl` | take out | take the orange out of the bowl · remove the orange from the bowl · get the orange out of the bowl | reverse action, grasp inside a container |
| 7 | `push_cube` | push | push the rubik's cube left (4) · push the rubik's cube right (4) | non-grasp motion, direction words |
| 8 | `push_bowl` | push | push the bowl forward (4) · push the bowl back (4) | pushing a large object / container |
| 9 | `needoh_next_to_orange` | place next to | put the needoh next to the orange · place the blue needoh beside the orange · move the needoh next to the orange | placement relative to another object |
| 10 | `orange_next_to_duck` | place next to | put the orange next to the duck · place the orange beside the yellow duck · move the orange next to the duck | same relation, roles swapped |

Each object appears in at least two tasks. The bowl is both a container and
a pushed object. Each primitive has at least two tasks with different objects.

## Varying the 8 demos (same schedule for every task)

| Demo | Target position | Other objects on table | Extra |
|---|---|---|---|
| 1 | front-left | none | |
| 2 | front-right | 1 | |
| 3 | back-left | 2 | |
| 4 | back-right | all 4 | |
| 5 | center | 1 | target rotated / upside down |
| 6 | near the arm base | 2 | |
| 7 | far edge of reach | all 4 | **recovery**: miss the first grasp on purpose, then regrasp |
| 8 | anywhere | all 4 | different cloth or lighting |

- In bowl tasks, move the bowl every demo, independently of the target.
  Otherwise the model learns "the bowl is always there".
- With other objects on the table, only the prompt says which one to grab.
  That is what teaches language grounding.
- Keep the camera mounts fixed for the whole round. The JEV transfer result
  (`jev-improve/README.md`) showed a moved wrist camera costs ~30 points.
- Start every demo from the same home pose. End by lifting 5-10 cm, hold
  briefly, then press Enter. Don't leave idle frames at the end (the hover
  failure in `docs/jev.md`).
- Steady teleop speed with no long pauses mid-task.

## Recording

Leader-follower teleop: the far arm (can_piper2) leads by hand, the close arm
(`piper_1.json`, cam_high + Gemini 305 cam_wrist) follows and is recorded.
`scripts/record_generalist.sh` holds all 28 runs (one per phrasing) and wraps
`make record`. The recorder never appends to an existing dataset, so each run
gets its own dir, `demos/generalist/<task>_p<N>` (`_b`, `_c` if a run is
quit early); `merge` joins them per task afterwards.

```bash
make record-check SKIP_LEADER=1                 # cameras + follower, nothing moves
scripts/record_generalist.sh status             # progress, x/80, next run
scripts/record_generalist.sh next               # record the next unfinished run
scripts/record_generalist.sh duck_in_bowl 2     # or a specific task + phrasing
scripts/record_generalist.sh merge              # demos/generalist/<task> per task
```

Keys: Space starts an episode, Enter saves it (after the 5-10 cm lift and
hold), `r` discards, `q` quits. Episodes start and end at a hover pose
(gripper ~12 cm above the fold, handle clear of the base); both arms hold it,
motors on, between episodes. Hold the far arm's handle before Space: it goes
limp. If a motor passes 55 C they park to cool; Space refuses above 60 C
(`make status`). `make record ... ` with `--park-between` (teleop flag)
restores parking between episodes. Each run prints the
rows of the demo schedule it covers (demos 1-3, 4-6, 7-8; push tasks 1-4,
5-8). Record every task on the same arm and config. The two Pipers are
separate embodiments as far as cameras go.

On firmware S-V1.9-1 the full `make record-check` fails its leader step:
the leader sends no feedback frames while it leads, so the check has nothing
to compare. The broadcast the recorder saves works. If a park does not move
the far arm (it is stuck in drag-teach mode), press its teach button firmly.

## Round 2: 30 demos (2026-11-24)

What the voice demo showed round 1 lacks:

- Pushes come in two directions per object only (cube left/right, bowl
  forward/back).
- No demo starts holding an object. A retry after a place skill ended with
  the cube still in the gripper had never been seen, and the model never let go.
- No two-step demos.

| Task dir | Demos | Prompts |
|---|---|---|
| `push_duck` | 6 | push the duck right / left / forward (2 each) |
| `push_needoh` | 4 | push the needoh right / left (2 each) |
| `push_cube_fwd` | 2 | push the rubik's cube forward |
| `held_put_down` | 6 | put down the rubik's cube (2) · put down the duck (2) · set the needoh down on the table · drop the orange |
| `held_in_bowl` | 4 | put the rubik's cube in the bowl (2) · put the duck in the bowl (2) |
| `stack_in_bowl` | 8 | put the duck in the bowl and then put the needoh on top of it (3) · put the needoh in the bowl and then put the rubik's cube on top of it (3) · put the rubik's cube in the bowl and then put the duck on top of it (2) |

All 30 are one recorder session (`teleop --plan`, plan in
`demos/generalist2/plan.txt`): before each Space it shows that episode's
prompt and layout, and each episode saves with its own prompt. `r` redoes the
same episode. `q` stops; `next` then carries on in a new `session_<x>` dir.

```bash
ROUND=2 scripts/record_generalist.sh status    # x/30 saved, the next episodes
ROUND=2 scripts/record_generalist.sh next      # record all 30 (or the rest)
ROUND=2 scripts/record_generalist.sh merge     # -> demos/generalist2_v1
```

- **Pushes:** use the same left/right as round 1. Push 10-15 cm, then go back
  to the hover.
- **`held_*` episodes start holding the object** (`hand_object` in
  `real_robot/teleop.py`): Space hovers both arms and opens the close arm's
  gripper to 80 mm. Put the object between its jaws by hand. Space closes the
  jaws, and recording starts once you take the far arm's handle. Squeeze the
  leader's trigger to keep holding. To skip an episode, press q instead of
  the second Space.
- **`stack_in_bowl` is one episode for both objects.** Go from the first
  placement straight to the second object without stopping at the hover. A
  policy that pauses at the hover gets stopped there (`subtask_run`
  HoverStop).
- No round-2 prompt is a held-out prompt. Train on both rounds by merging
  `demos/generalist_v1` and `demos/generalist2_v1` (`make merge`), then
  convert.

## Held-out evaluation (never record these)

| Prompt | What it tests |
|---|---|
| put the orange in the bowl | orange only seen picked/removed; "in the bowl" only with other objects |
| pick up the needoh | needoh only seen placed |
| take the duck out of the bowl | "take out" only seen with the orange |
| put the cube next to the duck | new object pair for "next to" |
| pick up the *[marker / mug / any new desk object]* | truly unseen object: the real generalist test |

Run each 5 times from varied layouts, alongside 1-2 trained prompts as a
sanity check. Passing the first four means it is combining skills. Passing
the last one is pretraining transfer.

## Limits and next round

80 demos of five objects teach Piper kinematics and these primitives. Broad
object coverage comes from `pi05_base`. If held-out prompts fail:

1. New objects first (aim for 30-50 over time), not more demos of these five.
2. Then more primitives: stack, open/close, flip.
3. If held-out scores drop as the fine-tune trains longer, try LoRA or a DROID
   co-training slice.
