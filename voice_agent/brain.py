"""The planner and checker: Claude turns a command into subtasks and judges each one.

ClaudeBrain calls the Claude API (Opus 5.5 by default) with the camera images.
ClaudeCodeBrain asks the same questions through the Claude Code CLI (`claude -p`, a fresh
headless task per call, logged-in account, no API key): it reads the camera images
with the Read tool and answers with --json-schema.
Its answers are JSON constrained by a schema, and every subtask prompt is one of
skills.PROMPTS, so the arm only ever gets a prompt it was trained for (or a
known untried combination).

ScriptedBrain needs no API: the command is a list of skill prompts separated by
"then" or ";", and a subtask counts as done when the arm came back to hover.
"""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass, field

from . import skills

MODEL = "claude-opus-5-5"
# Claude Code brain default: Opus (since 2026-12-03; was Sonnet, ~half the cost per call).
CODE_MODEL = "claude-opus-5-5"

PLAN_SYSTEM = """You plan tasks for a single 6-joint robot arm (AgileX Piper) with a parallel gripper,
working on a tabletop. A learned policy (pi0.5) runs one short skill at a time from a text prompt.
The user gives a spoken command (transcribed, so expect small speech-recognition errors).
You see the top camera and the wrist camera.

{skills}

Plan rules:
- Break the command into an ordered list of subtasks. Each subtask is exactly one prompt from the
  allowed list (the schema enforces it). Order them so each is possible when it runs (e.g. take
  something out of the bowl before putting something else in, if it would not fit).
- Use what you see: skip steps already done, and ask instead of guessing when the command names an
  object that is not on the table or is ambiguous.
- If the command cannot be done with these skills, return no subtasks and explain in `say`.
- Every skill starts at the hover pose. Most start with an empty gripper; only two were also
  learned while holding: right after "pick up X" or "take X out of the bowl", the next subtask
  may be "put down X" or "put X in the bowl" (the same X). Never plan any other skill while the
  arm is holding something. Prefer one placement skill ("put X in the bowl", "put X next to Y")
  over a pick followed by a place. Use "put down X" only right after picking X up, or when the
  arm is already holding X.
- The arm may already be holding an object when you plan (a failed placement, or the user asks
  to drop it). It is holding only if the gripper width is well above ~5 mm AND the object is
  between the jaws in the wrist camera; a closed gripper (under ~5 mm) holds nothing, whatever
  is in front of it. If it is holding X, the first subtask must be "put down X" or "put X in the
  bowl" (pi0.5 sets it down; never assume the gripper will just be opened). Then continue with
  the user's command from there.
- To put one object in the bowl and another on top of it, use the single stack skill ("put X in
  the bowl and then put Y on top of it") when that pair was recorded in training.
- Fewer steps is better. Do not add steps the user did not ask for.
- `say` is one short spoken-style sentence back to the user."""

CHECK_SYSTEM = """You check a tabletop robot arm's progress on a multi-step task.
A learned policy just ran one subtask. You get the images from before and after it, and how the
run ended: "done" means the arm went back to its hover pose by itself (the policy thinks it
finished), "timeout" means it ran out of steps, "failed" means it was stopped or errored.
Pushes, put downs and stacks usually end by "timeout" even when they worked: their demos do not
return to the hover. Judge those from the images only.

{skills}

Judge from the after images whether this subtask's goal is met, then choose:
- next: it worked (or is close enough for the user's command); go to the next subtask.
- retry: it did not work but the same prompt could work on a second try (e.g. a missed grasp).
- replan: the scene changed so the remaining plan no longer fits (something fell, moved, or the
  goal is already met); a new plan will be made from the current scene.
- stop: unsafe, stuck, or repeated failure; stop and tell the user.
A placement subtask ("put X in the bowl", "put X next to Y") is only a success if the gripper
let go: an object resting on the table or in the bowl while still between the fingers is not
placed, however it looks. Look at the wrist camera for the object between the fingers, and
compare the gripper width to the object (the Rubik's cube fills ~60 mm of the jaws).
The measured gripper width is ground truth for what the gripper holds; images are not.
Fully closed (gripper_mm under ~5 mm) means the gripper holds nothing, even if the wrist camera
shows an object right in front of or between the jaws: that object is on the table, not held.
Only a width that matches an object's size (and does not close to ~0 when commanded shut) means
it is held. Never say the gripper holds something when the width says it is closed or open wide.
If runner_rc is not 0, the run crashed before or while the policy ran (a software error, not a
failed grasp): the arm did not attempt the task. Choose stop and tell the user the run crashed.
`observation` is one sentence on what the after images show. `say` is one short sentence to the user."""


FINAL_SYSTEM = """You give the final verdict on a tabletop robot arm's task.
You get the user's spoken command, the images from before the task started and after the last
step, and what each step did. Judge only from what the after images show whether the user's
command as a whole is done (objects where the command wants them). Be strict: a step that ran
without the goal visible in the images is not done, and an object still between the gripper's
fingers has not been placed.
The measured gripper width is ground truth for what the gripper holds; images are not.
Fully closed (gripper_mm under ~5 mm) means the gripper holds nothing, even if the wrist camera
shows an object right in front of or between the jaws: that object is on the table, not held.
Only a width that matches an object's size (and does not close to ~0 when commanded shut) means
it is held. Never say the gripper holds something when the width says it is closed or open wide.
`observation` is one sentence on the final scene. `say` is one short sentence to the user."""


def final_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "done": {"type": "boolean"},
            "observation": {"type": "string"},
            "say": {"type": "string"},
        },
        "required": ["done", "observation", "say"],
        "additionalProperties": False,
    }


def plan_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "subtasks": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "prompt": {"type": "string", "enum": skills.PROMPTS},
                        "goal": {"type": "string"},
                    },
                    "required": ["prompt", "goal"],
                    "additionalProperties": False,
                },
            },
            "question": {"type": "string",
                         "description": "empty unless you need the user to clarify"},
            "say": {"type": "string"},
        },
        "required": ["subtasks", "question", "say"],
        "additionalProperties": False,
    }


def check_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "success": {"type": "boolean"},
            "observation": {"type": "string"},
            "next": {"type": "string", "enum": ["next", "retry", "replan", "stop"]},
            "say": {"type": "string"},
        },
        "required": ["success", "observation", "next", "say"],
        "additionalProperties": False,
    }


@dataclass
class Plan:
    subtasks: list[dict] = field(default_factory=list)  # [{"prompt", "goal"}]
    question: str = ""
    say: str = ""


@dataclass
class Verdict:
    success: bool
    observation: str
    next: str  # next | retry | replan | stop
    say: str = ""


def image_blocks(snap: dict, label: str) -> list[dict]:
    blocks = []
    for name, path in sorted(snap.get("images", {}).items()):
        with open(path, "rb") as f:
            data = base64.standard_b64encode(f.read()).decode("utf-8")
        blocks.append({"type": "text", "text": f"{label}: {name}"})
        blocks.append({"type": "image",
                       "source": {"type": "base64", "media_type": "image/jpeg", "data": data}})
    return blocks


def state_text(snap: dict) -> str:
    return (f"arm joints (deg) {snap.get('joints_deg')}, gripper {snap.get('gripper_mm')} mm"
            + (f", end pose (mm, deg) {snap['end_pose_mm_deg']}" if "end_pose_mm_deg" in snap else ""))


@dataclass
class Final:
    done: bool
    observation: str
    say: str = ""


def final_payload(command: str, history: list[dict]) -> str:
    return json.dumps({"command": command, "steps": history}, indent=1)


class ClaudeBrain:
    def __init__(self, model: str = MODEL, effort: str = "medium", client=None):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()  # ANTHROPIC_API_KEY or an `ant auth login` profile
        self.client, self.model, self.effort = client, model, effort
        self.usage: list[dict] = []

    def _ask(self, system: str, content: list[dict], schema: dict) -> dict:
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=system.format(skills=skills.describe()),
            messages=[{"role": "user", "content": content}],
            output_config={"effort": self.effort,
                           "format": {"type": "json_schema", "schema": schema}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",  # on a refusal, the API re-runs the request on a fallback model
        )
        u = getattr(resp, "usage", None)
        if u is not None:
            self.usage.append({"in": u.input_tokens, "out": u.output_tokens, "model": resp.model})
        if resp.stop_reason == "refusal":
            raise RuntimeError(f"Claude declined: {getattr(resp, 'stop_details', None)}")
        if resp.stop_reason == "max_tokens":
            raise RuntimeError("Claude's answer was cut off (max_tokens)")
        text = next(b.text for b in resp.content if b.type == "text")
        return json.loads(text)

    def plan(self, command: str, snap: dict, history: list[dict] | None = None) -> Plan:
        content = image_blocks(snap, "current scene")
        content.append({"type": "text", "text": state_text(snap)})
        if history:
            content.append({"type": "text", "text": "Already done this command (replanning from the "
                            "current scene):\n" + json.dumps(history, indent=1)})
        content.append({"type": "text", "text": f"Command: {command}"})
        d = self._ask(PLAN_SYSTEM, content, plan_schema())
        return Plan(subtasks=d["subtasks"], question=d["question"], say=d["say"])

    def check(self, command: str, plan: Plan, i: int, before: dict, after: dict,
              run: dict, history: list[dict]) -> Verdict:
        sub = plan.subtasks[i]
        content = image_blocks(before, "before") + image_blocks(after, "after")
        content.append({"type": "text", "text": json.dumps({
            "command": command,
            "plan": [s["prompt"] for s in plan.subtasks],
            "this_subtask": i + 1,
            "prompt": sub["prompt"], "goal": sub["goal"],
            "run_ended": run.get("status"), "runner_rc": run.get("runner_rc", 0),
            "arm_left_hover": run.get("left_hover"),
            "gripper_mm": run.get("grip_mm"), "gripper_commanded_mm": run.get("grip_cmd_mm"),
            "after_state": state_text(after),
            "earlier_attempts": history,
        }, indent=1)})
        d = self._ask(CHECK_SYSTEM, content, check_schema())
        return Verdict(**d)

    def final(self, command: str, start: dict, end: dict, history: list[dict]) -> Final:
        content = image_blocks(start, "before the task") + image_blocks(end, "after the last step")
        content.append({"type": "text", "text": final_payload(command, history)
                        + "\nend state: " + state_text(end)})
        return Final(**self._ask(FINAL_SYSTEM, content, final_schema()))


def claude_cli() -> str:
    """The Claude Code CLI: $CLAUDE_BIN, `claude` on PATH, or the VS Code extension's binary."""
    import glob
    import shutil

    from real_robot.rig import setting

    found = setting("CLAUDE_BIN") or shutil.which("claude")
    if not found and os.access(os.path.expanduser("~/.local/bin/claude"), os.X_OK):
        found = os.path.expanduser("~/.local/bin/claude")  # the native installer's place
    if not found:
        bins = glob.glob(os.path.expanduser(
            "~/.vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude"))
        key = lambda p: [int(x) for x in re.findall(r"claude-code-([\d.]+)", p)[0].split(".")]  # noqa: E731
        found = max(bins, key=key) if bins else None
    if not found:
        raise RuntimeError("Claude Code CLI not found: set CLAUDE_BIN (rig.env) or put `claude` on PATH")
    return found


class ClaudeCodeBrain:
    """Plans and checks through headless Claude Code (`claude -p`), one fresh task per call.

    The images are passed as file paths; the task may only use the Read tool to look at them.
    Answers are constrained by --json-schema (the same schemas as ClaudeBrain), so the planner
    can still only choose prompts from skills.PROMPTS."""

    def __init__(self, model: str | None = CODE_MODEL, effort: str | None = None, cli: str | None = None,
                 timeout: float = 240.0, run=None):
        self.cli = cli or claude_cli()
        self.model, self.effort, self.timeout = model or CODE_MODEL, effort, timeout
        self.run = run or subprocess.run
        self.usage: list[dict] = []

    def _ask(self, system: str, text: str, images: list[tuple[str, str]], schema: dict) -> dict:
        lines = [f"- {label}: {os.path.abspath(path)}" for label, path in images]
        prompt = ("Camera images (open each with the Read tool before answering):\n" + "\n".join(lines)
                  + "\n\n" + text)
        argv = [self.cli, "-p", prompt, "--system-prompt", system.format(skills=skills.describe()),
                "--tools", "Read", "--allowedTools", "Read", "--output-format", "json",
                "--no-session-persistence", "--json-schema", json.dumps(schema)]
        if self.model:
            argv += ["--model", self.model]
        if self.effort:
            argv += ["--effort", self.effort]
        t0 = time.time()
        p = self.run(argv, capture_output=True, text=True, timeout=self.timeout)
        try:
            out = json.loads(p.stdout)
        except ValueError:
            raise RuntimeError(f"claude -p failed (rc {p.returncode}): {(p.stderr or p.stdout)[-400:]}")
        self.usage.append({"s": round(time.time() - t0, 1), "cost_usd": out.get("total_cost_usd"),
                           "turns": out.get("num_turns")})
        if out.get("is_error") or out.get("structured_output") is None:
            raise RuntimeError(f"claude -p: {out.get('subtype')}: {str(out.get('result'))[:300]}")
        return out["structured_output"]

    @staticmethod
    def _images(snap: dict, label: str) -> list[tuple[str, str]]:
        return [(f"{label} {name}", path) for name, path in sorted(snap.get("images", {}).items())]

    def plan(self, command: str, snap: dict, history: list[dict] | None = None) -> Plan:
        text = state_text(snap)
        if history:
            text += ("\nAlready done this command (replanning from the current scene):\n"
                     + json.dumps(history, indent=1))
        text += f"\nCommand: {command}"
        d = self._ask(PLAN_SYSTEM, text, self._images(snap, "current scene"), plan_schema())
        return Plan(subtasks=d["subtasks"], question=d["question"], say=d["say"])

    def check(self, command: str, plan: Plan, i: int, before: dict, after: dict,
              run: dict, history: list[dict]) -> Verdict:
        sub = plan.subtasks[i]
        text = json.dumps({
            "command": command, "plan": [s["prompt"] for s in plan.subtasks], "this_subtask": i + 1,
            "prompt": sub["prompt"], "goal": sub["goal"], "run_ended": run.get("status"),
            "runner_rc": run.get("runner_rc", 0), "arm_left_hover": run.get("left_hover"),
            "gripper_mm": run.get("grip_mm", after.get("gripper_mm")),
            "gripper_commanded_mm": run.get("grip_cmd_mm"), "after_state": state_text(after),
            "earlier_attempts": history}, indent=1)
        d = self._ask(CHECK_SYSTEM, text, self._images(before, "before") + self._images(after, "after"),
                      check_schema())
        return Verdict(**d)

    def final(self, command: str, start: dict, end: dict, history: list[dict]) -> Final:
        d = self._ask(FINAL_SYSTEM, final_payload(command, history) + "\nend state: " + state_text(end),
                      self._images(start, "before the task") + self._images(end, "after the last step"),
                      final_schema())
        return Final(**d)


class ScriptedBrain:
    """No API: the command lists the prompts ("put the duck in the bowl then push the bowl back")."""

    SPLIT = re.compile(r"\s*(?:;|,?\s*\band then\b|,?\s*\bthen\b)\s*")

    def plan(self, command: str, snap: dict, history: list[dict] | None = None) -> Plan:
        parts = [p.strip().lower().rstrip(".") for p in self.SPLIT.split(command) if p.strip()]
        bad = [p for p in parts if p not in skills.PROMPTS]
        if bad or not parts:
            return Plan(question="Not a skill prompt: " + "; ".join(bad or [command])
                        + ". Use prompts like 'put the duck in the bowl', joined with 'then'.")
        done = {h["prompt"] for h in history or [] if h.get("success")}
        return Plan(subtasks=[{"prompt": p, "goal": p} for p in parts if p not in done],
                    say=f"{len(parts)} step(s).")

    def final(self, command: str, start: dict, end: dict, history: list[dict]) -> Final:
        ok = bool(history) and all(h.get("success") for h in history)
        return Final(done=ok, observation="no camera check (scripted brain)",
                     say="Done." if ok else "Not every step finished.")

    def check(self, command, plan, i, before, after, run, history) -> Verdict:
        ok = run.get("status") == "done"
        return Verdict(success=ok, observation=f"run ended {run.get('status')}",
                       next="next" if ok else "stop",
                       say="done" if ok else "the arm did not finish; stopping")


class RouterBrain:
    """Commands that map onto trained skill prompts run directly (no Claude); the rest go to `fallback`
    (voice_agent/router.py has the parser).

    Routed plans are checked like ScriptedBrain while runs come back to the hover (no Claude). A run that doesn't
    (timeout, abort) goes to the fallback (Claude), which looks at the cameras and decides next / retry / replan:
    a timeout can still be a finished task, and a replan continues from the current scene (2026-12-01). With no
    fallback, an unfinished run is retried (up to --retries). check_with_fallback: Claude checks every routed
    subtask and the end result."""

    def __init__(self, fallback=None, check_with_fallback: bool = False, log=print):
        from .router import route_detail
        self.route, self.fallback, self.check_with_fallback, self.log = route_detail, fallback, check_with_fallback, log
        self.scripted = ScriptedBrain()
        self.routed = False
        self.claude_checked = False  # this command: a routed run went to Claude's check
        self.model = getattr(fallback, "model", None)

    def plan(self, command: str, snap: dict, history: list[dict] | None = None) -> Plan:
        prompts, ignored = (None, []) if history else self.route(command)  # replans need the scene: Claude
        self.routed = prompts is not None
        if not history:
            self.claude_checked = False
        if self.routed:
            self.log(f"router: {command!r} -> {prompts}" + (f" (ignored: {' '.join(ignored)})" if ignored else ""))
            return Plan(subtasks=[{"prompt": p, "goal": p} for p in prompts], say=f"{len(prompts)} step(s).")
        if self.fallback is None:
            return Plan(question=f"Couldn't map {command!r} to a trained skill (no Claude fallback configured).")
        self.log(f"router: {command!r} -> Claude")
        return self.fallback.plan(command, snap, history)

    def _who(self):
        return self.fallback if (not self.routed or self.check_with_fallback) and self.fallback else self.scripted

    def check(self, command, plan, i, before, after, run, history) -> Verdict:
        who = self._who()
        if who is self.scripted and run.get("status") != "done":
            if self.fallback:
                self.claude_checked = True
                return self.fallback.check(command, plan, i, before, after, run, history)
            v = self.scripted.check(command, plan, i, before, after, run, history)
            return Verdict(success=False, observation=v.observation, next="retry", say="the arm did not finish")
        return who.check(command, plan, i, before, after, run, history)

    def final(self, command: str, start: dict, end: dict, history: list[dict]) -> Final:
        who = self.fallback if self.claude_checked and self.fallback else self._who()
        return who.final(command, start, end, history)
