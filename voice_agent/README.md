# Voice agent: command → Claude plan → pi0.5 subtasks

Claude (Opus 5.5) turns a command into subtasks. The generalist pi0.5
([generalist/TRAINING.md](../generalist/TRAINING.md)) runs one subtask at a time.
After each one Claude looks at the cameras and decides what happens next.
Commands are typed, or spoken (`--voice`: push to talk, local Whisper on the GPU,
`voice_agent/speech.py`). Claude runs as headless Claude Code by default (`claude -p` on the
logged-in account, no API key).

## Voice demo (2026-11-24)

```bash
python -m voice_agent.speech --list            # with voice_agent/.venv/bin/python: microphones
voice_agent/.venv/bin/python -m voice_agent.speech --mic <source>   # talk test, prints transcripts
bash voice_agent/demo.sh                       # live; DRY=1 for a dry run; MIC=<source>
```

`demo.sh` starts run 1's policy server (`~/.cache/real_robot/gen_run1.sock`) if it isn't up, then
runs the agent with `--voice --yes --live`: Enter, speak, Enter. Claude Code plans, and the arm runs
each step without asking. Claude checks each step, then the whole command from the cameras
(`final check: DONE / NOT DONE`). An arm left off the hover is moved back to it first, and when the final check says done the arm returns to the hover (home; skipped within 3°, `--home-dev`). A placement only counts if the gripper let go: Claude is told to check the wrist camera and the gripper width (2026-11-24 it passed a Rubik's cube still held in the jaws next to the duck). Width vs command can't tell held from released (both cube runs ended ~6 mm wider than commanded, one released), so snapshots log `gripper_effort` to calibrate a measured check. A step never starts with something in the gripper (> 15 mm, `--release-mm`): live, the agent moves to the hover, opens the gripper so the object drops, and closes it, because every skill was learned empty-handed and a retry holding the cube could not let go of it.
Over-limit jumps are capped (`piper_1_clamp.json`), not aborted. Ctrl-C stops the current step.

Timing per command:
- Claude Code on Sonnet 5.5 (default; `--model claude-opus-5-5` for Opus): ~5-6 s per call (plan, a check per step, a final check), ~$0.10 each, about half Opus's cost.
- Whisper small.en: < 0.5 s per command.
- pi0.5: up to 60 s per step.

```
command ─► snapshot ─► Claude plan ─► you confirm ─► for each subtask:
                                                       pi0.5 runs it (subtask_run)
                                                       until the arm is back at hover
                                                       ─► snapshot ─► Claude check
                                                          next / retry / replan / stop
```

## Pieces

| File | Runs in | What |
|---|---|---|
| `voice_agent/agent.py` | `voice_agent/.venv` | The loop: plan, confirm, run, check. Logs to `voice_agent/logs/<time>/`. |
| `voice_agent/brain.py` | `voice_agent/.venv` | `ClaudeCodeBrain` (default): plan / check / final check through headless `claude -p` with `--json-schema`; images read with the Read tool. `ClaudeBrain`: the same through the API. `ScriptedBrain`: no Claude, you type the prompts. |
| `voice_agent/speech.py` | `voice_agent/.venv` | Push to talk (`parecord`, Enter to start and stop) + faster-whisper on the GPU (cuDNN from pip wheels; re-execs with them on `LD_LIBRARY_PATH`). |
| `voice_agent/demo.sh` | | The voice demo: server + agent with `--voice --yes --live`. |
| `voice_agent/skills.py` | `voice_agent/.venv` | The only prompts pi0.5 is given: 5 skills over the 5 objects (48 prompts). 12 match recorded training phrasings; the rest are flagged as untried. |
| `real_robot/subtask_run.py` | LeRobot venv | `real_robot.runner` plus a hover stop: the subtask ends when J2-J6 have left the hover (> 40°) and come back (< 30°, 5 checks in a row, ~0.8 s; set from `real_robot/hover_replay.py` on the demos). `--max-steps` is the fallback. Prints `SUBTASK_RESULT {json}`. |
| `real_robot/snapshot.py` | LeRobot venv | One frame per camera + joint state + end pose. Connects passive: never powers or moves the arm. Prints `SNAPSHOT {json}`. |

The agent has its own venv on purpose. It calls the two `real_robot` modules as
subprocesses in the LeRobot venv, so installing the Claude SDK (or Whisper later)
never touches the packages training and the policy server use.

### How a subtask ends

Every generalist demo starts and ends near the hover pose (`HOVER_J2_TO_J6` in
`real_robot/piper.py`; ends are a median 15° off, up to 46°, hence the loose
30° return threshold). A policy trained on them goes back to hover when it
thinks it is done, so "back at hover" is the handoff signal:

- `done`: back at hover. Claude still checks the images: the policy can return
  to hover without finishing (missed grasp).
- `timeout`: hit `--max-steps` without returning (default 1800, ~60 s at speed 1;
  push 1050, put down 900, stack 2400 from `skills.MAX_STEPS`, unless `--max-steps` is given).
- `failed`: runner error, safety abort or Ctrl-C.

Between subtasks the arm stays enabled, holding where the subtask ended: at hover
after `done`, anywhere after `timeout`. Live, the agent will not start a subtask with
J2-J6 more than 30° from the hover (`--max-start-dev`; demos start within 28°); move
the arm back first. `--max-steps 1800` (60 s) is ~3x the median demo; next-to demos
run 17-25 s (one 40 s). It was 900 (30 s) until 2026-11-24, which cut off live cube and
orange runs that were still working (the policy is slower live than the demos).

Round 2 (run 3 onward) adds pushes of the duck and needoh, put down, put in the bowl
right after a pick, and two-object stacks ("put X in the bowl and then put Y on top of
it", 3 recorded pairs). After "pick up X" or "take X out of the bowl" the plan may
continue with "put down X" or "put X in the bowl"; the agent then keeps the object
instead of dropping it (`skills.may_start_holding`). Any other skill still starts
empty-handed. Most round-2 push, put-down and stack demos end away from the hover
(`hover_replay` on generalist_v2: 11/12 pushes, 3/6 put-downs, 5/8 stacks never fire),
so those usually end by `timeout` at their per-skill cap, and Claude is told to judge
them from the images.

### Claude's choices after each subtask

- `next`: goal met, go on.
- `retry`: same prompt again, at most `--retries` (1) per subtask.
- `replan`: new plan from the current scene and what was done, at most
  `--replans` (2) per command. The new plan is shown and confirmed again.
- `stop`: unsafe, stuck or repeated failure.

The plan is always shown before the arm moves. Prompts outside the recorded
phrasings are marked `[untried combination]`.

## Setup

```bash
bash voice_agent/setup.sh
```

Then a Claude API key, in the shell that runs the agent: `export ANTHROPIC_API_KEY=...`
(or `ant auth login`). Without one, `--brain scripted` still works.

## Run

1. Policy server with the generalist checkpoint, on its own socket. The cube
   server owns the default `policy.sock`, and a new server unlinks whatever is
   at its path, so the default would cut the cube server off. The agent's
   `--policy-server` default is this socket:

   ```bash
   make policy-server CKPT_HF=outputs/<generalist run>/checkpoints/<step>/pretrained_model_merged POLICY_SOCK=$HOME/.cache/real_robot/generalist.sock
   ```

   Stop it with `make policy-server-stop POLICY_SOCK=$HOME/.cache/real_robot/generalist.sock`.
   `--config` defaults to `piper_1_banana.json` (30 Hz, gripper 0..1), what the
   generalist data was converted with; `piper_1.json` fails the runner's preflight.

2. Dry run first (the policy runs, the arm does not move):

   ```bash
   voice_agent/.venv/bin/python -m voice_agent.agent --ckpt outputs/<run>/checkpoints/<step>/pretrained_model_merged
   ```

3. Live, hand on the e-stop:

   ```bash
   voice_agent/.venv/bin/python -m voice_agent.agent --ckpt <same> --live
   ```

Options: `--text "..."` for one command, `--yes` to skip confirmations,
`--brain scripted` (type prompts joined with "then"), `--effort low|medium|high`,
`--model claude-fable-5-2`, `--backend mock` (no robot), `-v` to see runner output.

## Claude API details

- Model `claude-opus-5-5`, effort `medium`, adaptive thinking (the default; it
  can't be turned off on Opus 5.5).
- Output is JSON constrained by a schema (`output_config.format`). The planner's
  prompt field is an enum of `skills.PROMPTS`, so it can't invent a prompt.
- Server-side refusal fallback is on (`fallbacks: "default"`, beta
  `server-side-fallback-2026-07-01`). If Opus declines a request, the API re-runs
  it on a fallback model.
- Images: both cameras as JPEG, before planning and after each subtask (the
  checker gets before and after).
- Token usage per call is logged in `events.json`.

## Tests

```bash
voice_agent/.venv/bin/python -m unittest discover -s tests -p test_voice_agent.py
```

```bash
~/lerobot_robot_piper/.venv/bin/python -m unittest discover -s tests -p test_subtask_run.py
```

No API calls and no robot: fake Claude client, fake robot, mock backend.

## Status (2026-11-22)

- Built and unit-tested (18 tests). The SDK accepts the request shape (checked
  against the API with a dummy key: 401, no parameter errors).
- Not yet run with a real key, the real arm or the generalist checkpoint (run 1
  still training).
- Next: run 1 eval on single prompts, then this loop dry, then live; then
  Whisper for voice.

## Related

`target_select/` (2026-11-05) is an earlier command agent for a different
model (one skill: pick an object into the bowl). Its planner is rules plus a
local Qwen2.5-3B, and you press `d` when each step is done. This agent replaces
both with Claude, and the done key with the hover return plus Claude's check.

## Router: skip Claude for commands that name a trained skill (2026-11-30)

`--brain router` parses the command (`voice_agent/router.py`): verb, objects in order and direction. It maps
synonyms (rubber duck → duck, cube → rubik's cube, squishy ball → blue needoh, grab/lift → pick up, move + direction →
push) and runs the matching prompt from `skills.PROMPTS` with no Claude call. Clauses joined by "then" / ";" become
steps; a stack is one skill.

Word order is free: roles come from cue words ("next to X", "on top of X", "out of the bowl"), and "it" refers to the previous step's object. Harmless extra words ("carefully", "little") are ignored and logged, up to 3. Words that change the meaning (not, unless, if, all, both, near, behind, away, ...) go to Claude. Anything else it can't fully account for goes to `--router-fallback` (claude-code by default, or claude, or none = ask
the user). Examples: an unknown word ("carefully"), a push with no direction, an object not on the rig, "it",
"clean up the table". Replans also go to Claude.

- **Routed steps** are checked like `--brain scripted` (the run ended at hover).
- **`--router-check`:** Claude also checks routed steps, but never plans them.

```bash
voice_agent/.venv/bin/python -m voice_agent.agent --brain router --ckpt <merged> --text "grab the rubber duck"
voice_agent/.venv/bin/python -m unittest discover -s tests -p test_voice_router.py
```

All 41 recorded training phrasings route. Use `--router-fallback none` for the shadow-skip and 3-vs-10-step runs
(generalist/JEV.md), so no Claude call sits between the arms of an A/B.
