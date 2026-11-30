# Generalist dataset, round 1: 80 Piper demos, 10 tasks

The first recording round of the generalist plan in
[docs/generalist_dataset.md](../docs/generalist_dataset.md). The goal is a pi0.5
fine-tune that does basic manipulation on whatever object it is told:
pick, place in, take out, push, place next to.

- 80 teleoperated episodes, 10 tasks × 8 demos, 28 instruction phrasings, 5 objects.
- 46,394 frames at 30 fps (25.8 min).
- Recorded 2026-11-19 (2 runs) and 2026-11-20 09:51–10:49.
- What happened while building it, including failures, is in [NOTEBOOK.md](NOTEBOOK.md).
- Code, configs and source runs: [provenance/generalist_v1.json](provenance/generalist_v1.json).
- **Round 2** (2026-11-24, 30 episodes: pushes of new objects, put down, place from holding,
  two-object stacks): `demos/generalist2/` (plan in `plan.txt`), merged as `demos/generalist2_v1`
  and with round 1 as `demos/generalist_v2` / `demos/generalist_v2_pi05` (110 episodes, 41 wordings).
  One-wording copy for run 4: `demos/generalist_v2_1w_pi05` (`generalist/make_single_wording.py`).
  Models trained on it and their results: [TRAINING.md](TRAINING.md) Status.

## Where the data is

| Path | What |
|---|---|
| `demos/generalist/<task>_p<N>[_b]/` | Raw recordings: one LeRobot dataset per run (one phrasing). `_b` is a second session of a run that was stopped early. |
| `demos/generalist_v1/` | All 29 run datasets merged (80 episodes). Every episode keeps its own instruction. |
| `demos/generalist_v1_pi05/` | Converted for pi0.5 Piper fine-tuning (see [Conversion](#conversion)). |
| `demos/generalist_discarded/` | One episode recorded before the hover start. It is really a duck-in-bowl demo labelled "pick up the yellow duck". Kept, not used. |
| `generalist/checks/round1_20261120.txt` | Per-episode quality check of all 80 (`scripts/check_generalist.py`). |

## Tasks

| # | Task | Phrasings (episodes) | Frames | Teaches |
|---|---|---|---|---|
| 1 | pick_duck | pick up the yellow duck (3) · grab the rubber duck (3) · lift the duck (2) | 4,980 | grasp on an irregular shape |
| 2 | pick_orange | pick up the orange (3) · grab the orange (3) · lift the orange (2) | 4,500 | round object that rolls |
| 3 | cube_in_bowl | put the rubik's cube in the bowl (3) · place the cube into the bowl (3) · drop the rubik's cube in the bowl (2) | 4,455 | container placement |
| 4 | needoh_in_bowl | put the blue needoh in the bowl (3) · place the squishy ball into the bowl (3) · drop the needoh in the bowl (2) | 4,449 | soft, deformable grasp |
| 5 | duck_in_bowl | put the duck in the bowl (3) · place the rubber duck into the bowl (3) · drop the yellow duck in the bowl (2) | 4,374 | same goal as 3–4, another object |
| 6 | orange_out_of_bowl | take the orange out of the bowl (3) · remove the orange from the bowl (3) · get the orange out of the bowl (2) | 3,821 | grasp inside a container |
| 7 | push_cube | push the rubik's cube left (4) · push the rubik's cube right (4) | 4,158 | non-grasp motion, direction words |
| 8 | push_bowl | push the bowl forward (4) · push the bowl back (4) | 4,764 | pushing a large object |
| 9 | needoh_next_to_orange | put the needoh next to the orange (3) · place the blue needoh beside the orange (3) · move the needoh next to the orange (2) | 5,278 | placement relative to an object |
| 10 | orange_next_to_duck | put the orange next to the duck (3) · place the orange beside the yellow duck (3) · move the orange next to the duck (2) | 5,615 | same relation, roles swapped |

Objects: yellow rubber duck, light-blue bowl, Rubik's cube, blue NeeDoh, orange.
The doc's held-out evaluation prompts were never recorded:

- put the orange in the bowl
- pick up the needoh
- take the duck out of the bowl
- put the cube next to the duck
- pick up an unseen object

Directions, as checked in the top camera:

- "left" moves the cube toward the bottom of the cam_high image, "right" toward the top.
- "forward" moves the bowl away from the arms, "back" toward them.

## Rig and recording setup

- **Arms:** two AgileX Piper arms on firmware S-V1.9-1 (updated 2026-11-19 from S-V1.8-3).
  - The far arm (`can_piper2`, `piper_2.json`) leads by hand. It has a handle fitted.
  - The close arm (`can_piper1`, `piper_1.json`) follows through `SafetyFilter` and is the one recorded.
- **Cameras:** 640×480 at 30 fps, MJPG.
  - `cam_high`: the stationary top-down camera on USB port 5.2.
  - `cam_wrist`: an Orbbec Gemini 305 color stream on the close arm's wrist, added 2026-11-19 in place of a RealSense D455. Configured by USB path (port 5.4, interface 1.4), not by id; see the notebook.
- **Recorder:** `make record` (`real_robot/teleop.py --record`, `real_robot/recorder.py`), driven by [scripts/record_generalist.sh](../scripts/record_generalist.sh).
  - One session per phrasing. Space starts an episode, Enter saves it, `r` discards it.
- **Start and end pose ("hover"):** `HOVER_J2_TO_J6` in `real_robot/piper.py`, J2 4.5°, J3 -20.2°, J5 22°.
  - It is the pose the operator held the leader at, with the gripper about 12 cm above the fold and the handle clear of the base.
  - Both arms hold it, motors on, between episodes. They park to cool if any motor passes 55 °C.
  - Moves to and from it are staged so the gripper never turns while it is low near the base.
- **Far arm park:** J5 is 21° (`park_j5` in `piper_2.json`), not the shared 36.8°, because the handle pushed into the base and stalled J5.
- **Per-episode schedule:** the doc's 8-demo layout (target position, 0–4 other objects, bowl moved every demo). In practice it was followed loosely; the layouts vary widely across episodes.

## Quality

Every episode was checked two ways: [scripts/check_generalist.py](../scripts/check_generalist.py) numbers, and frame sheets (start, 1/3, 2/3, end of `cam_high`, plus the end of `cam_wrist`) viewed by hand.

- **Outcome:** 80 / 80 do the instructed task.
  - Every pick ends with the object held and lifted (gripper 32–54 mm at the end).
  - Every in-bowl ends in the bowl, and every take-out ends with the bowl empty and the orange held.
  - Every push goes the stated direction with the gripper shut.
  - Every next-to ends adjacent.
- **Data integrity:** all frames and both videos decode. No frame gap is over 33 ms (no drops).
- **Style flags** (44 episodes; none is a content problem):

  | Flag | Episodes | Meaning |
  |---|---|---|
  | lag | 23 | follow lag p95 over 25°. The rubiks_bowl_v5 / cube_grid_a training data that produced working policies has a median of 12–13° and a max of 35°; here the max is 39°, highest in the push and next-to tasks. |
  | idle | 21 | 1.5–3 s still before Enter. Conversion trims it. |
  | start | 10 | episode started 3–5 cm above the hover (the leader was lifted before recording began). |
  | grip0 | 5 | gripper open (14–48 mm) at the start, mostly in the orange tasks. |

- **Gaps against the plan:**
  - Recovery demos (miss, then regrasp) are not clearly present. The gripper traces show single grasps, except `orange_next_to_duck_p3` ep1, which has two.
  - No cloth or lighting variation.
  - Both matter for robustness and go first in the next round.

## Conversion

`real_robot/convert_dataset.py`, the same mapping inference uses, was run as:

```bash
~/lerobot_robot_piper/.venv/bin/python -m real_robot.convert_dataset demos/generalist_v1 demos/generalist_v1_pi05
```

- **`observation.state` (13):** J1–J6 (J1 + 90° base offset), gripper as 0..1 of 0.07 m, and the end pose rotated by the base offset.
- **`action` (7):** the leader's joints (J1 + 90°) and gripper as 0..1.
- **Images:** `observation.images.base` = cam_high, `.wrist` = cam_wrist.
- **Idle trim:** each episode keeps 0.5 s before the leader first moves to 1.0 s after it last moves.
- **Running a model trained on it:** use the same flags as the Piper pi0.5 checkpoints on this rig (`--base-offset-deg 90 --end-pose-state`, camera map `cam_high:base,cam_wrist:wrist`).

Status and frame counts: see [NOTEBOOK.md](NOTEBOOK.md), 2026-11-20.

## Reproduce or extend

```bash
make record-check SKIP_LEADER=1          # cameras + follower, nothing moves
scripts/record_generalist.sh status      # progress and the next runs' layouts
scripts/record_generalist.sh next        # record the next unfinished run
~/lerobot_robot_piper/.venv/bin/python scripts/check_generalist.py --sheets /tmp/sheets
scripts/record_generalist.sh merge       # -> demos/generalist_v1 (MERGE_OUT=... for a new round)
make convert DIR=demos/generalist_v1 OUT=demos/generalist_v1_pi05
```

For a round 2, add runs to the `RUNS` table in `record_generalist.sh` under new task names, and merge into a new `MERGE_OUT`. Record new objects before more demos of these five (docs/generalist_dataset.md, "Limits and next round").
