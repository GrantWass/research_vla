"""Command -> Claude plan -> pi0.5 subtasks -> Claude check -> next subtask.

  voice_agent/.venv/bin/python -m voice_agent.agent --ckpt <merged checkpoint> [--live]
  voice_agent/.venv/bin/python -m voice_agent.agent --ckpt <...> --text "put the duck in the bowl"

Commands are typed, or spoken with --voice (push to talk, local Whisper; voice_agent/speech.py).
For each command:
  1. snapshot (real_robot.snapshot): both cameras + joint state
  2. Claude plans: a list of skill prompts (voice_agent/skills.py), shown before anything moves
  3. you confirm (Enter), unless --yes
  4. each subtask runs real_robot.subtask_run (pi0.5 through the policy server; ends when the
     arm is back at hover, or at --max-steps), then a new snapshot, then Claude checks it:
     next / retry (once) / replan from the current scene / stop
Without --live the runner is a dry run: the policy runs, the arm does not move.
--brain claude-code (default) plans and checks with headless Claude Code (`claude -p`, the
logged-in account); --brain claude uses the API (ANTHROPIC_API_KEY); --brain scripted needs
neither: type the prompts joined with "then". After the last subtask Claude checks the whole
command from the cameras. Live, an arm left away from the hover (e.g. after a timeout) is moved
back to it before the next subtask (--no-auto-hover stops instead), and when the final check
says done the arm returns to the hover (home). A step never starts with something in the
gripper: live, the agent opens it at the hover first (the object drops) and closes it.
Ctrl-C stops the current subtask (the arm holds where it is) and ends the command.
Everything is logged under voice_agent/logs/<time>/.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import asdict

from real_robot.rig import setting

from . import skills
from .brain import CODE_MODEL, MODEL, ClaudeBrain, ClaudeCodeBrain, Plan, RouterBrain, ScriptedBrain

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEROBOT_PY = setting("LEROBOT_PY")  # env, then rig.env (NEW_MACHINE.md), then ~/lerobot_robot_piper/.venv
EXAMPLES = skills.EXAMPLES  # shown at the start; follows VOICE_SKILLS


class Say:
    """Terminal output. Default: short plain lines (simple=None hides the line); --verbose: every
    detail (the `detail` text, plus the runner's output). note(): detail shown dimmed by default."""

    simple_mode = True

    def __call__(self, detail: str | None, simple: str | None = None) -> None:
        text = simple if self.simple_mode else detail
        if text is not None:
            print(text)

    def note(self, text: str) -> None:
        print(f"\033[2m{text}\033[0m" if self.simple_mode else text)


say = Say()


class Spinner:
    """Redraws one line while the arm works ("Doing: pick up the orange ⠹ 12 s") instead of printing a growing row."""

    FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def __init__(self, label: str, on: bool = True):
        self.label, self.on = label, on

    def __enter__(self):
        if self.on:
            self.t0, self.stop = time.time(), threading.Event()
            self.thread = threading.Thread(target=self._tick, daemon=True)
            self.thread.start()
        return self

    def _tick(self):
        k = 0
        while not self.stop.wait(0.1 if k else 0):
            print(f"\r{self.label} {self.FRAMES[k % len(self.FRAMES)]} {time.time() - self.t0:.0f} s ",
                  end="", flush=True)
            k += 1

    def __exit__(self, *exc):
        if self.on:
            self.stop.set()
            self.thread.join()
            print(f"\r{self.label} ({time.time() - self.t0:.0f} s)\033[K")


class Robot:
    """The two real_robot entry points, run in the LeRobot venv as subprocesses."""

    def __init__(self, args, log_dir: str):
        self.args, self.log_dir = args, log_dir
        self.n_snap = 0

    def _run(self, argv: list[str], tag: str, log_name: str, echo: bool) -> dict:
        cmd = [LEROBOT_PY, "-m", *argv]
        result = {}
        with open(os.path.join(self.log_dir, log_name), "w") as log:
            log.write(" ".join(cmd) + "\n")
            p = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, bufsize=1)
            try:
                for line in p.stdout:
                    log.write(line)
                    if line.startswith(tag + " "):
                        result = json.loads(line[len(tag) + 1:])
                    elif echo:
                        print("   |", line.rstrip()[:160])
                p.wait()
            except KeyboardInterrupt:
                p.wait()  # the child got the same Ctrl-C and stops the arm itself
                raise
        if not result:
            raise RuntimeError(f"{argv[0]} gave no result (exit {p.returncode}); "
                               f"see {os.path.join(self.log_dir, log_name)}")
        return result

    def snapshot(self, label: str) -> dict:
        self.n_snap += 1
        out = os.path.join(self.log_dir, f"snap{self.n_snap:02d}_{label}")
        return self._run(["real_robot.snapshot", "--backend", self.args.backend,
                          "--config", self.args.config, "--out", out],
                         "SNAPSHOT", f"snap{self.n_snap:02d}_{label}.log", echo=False)

    def subtask(self, prompt: str, n: int, attempt: int = 0) -> dict:
        a = self.args
        argv = ["real_robot.subtask_run", "--backend", a.backend, "--config", a.config,
                "--lerobot", a.ckpt, "--base-offset-deg", "90", "--noise-seed", str(a.noise_seed),
                "--end-pose-state",
                "--camera-map", "cam_high:base,cam_wrist:wrist", "--policy-server", a.policy_server,
                "--instruction", skills.to_policy(prompt), "--max-steps", str(a.max_steps or skills.max_steps(prompt) or 1800),
                "--execute-steps", setting("EXECUTE_STEPS"), "--speed", str(a.speed), "--async", "--blend-steps", "4",
                "--smooth-hz", "2", "--log-dir", os.path.join(self.log_dir, f"run{n:02d}")]
        if attempt:  # a retry: fresh sampling noise, else pi0.5 repeats the same attempt
            argv += ["--call-seed", str(a.noise_seed + attempt)]
        if a.grip_effort is not None:
            argv += ["--grip-effort", str(a.grip_effort)]
        if a.live:
            argv += ["--live", "--yes"]  # the plan was confirmed in this agent (or --yes)
        return self._run(argv, "SUBTASK_RESULT", f"run{n:02d}.log", echo=a.verbose)

    def release(self, open_mm: float = 80.0, wait_s: float = 1.0) -> str:
        """Open the gripper (object drops), then close it again; the arm does not move."""
        if not self.args.live or self.args.backend != "piper":
            raise RuntimeError("Robot.release is live-only (piper backend)")
        out = []
        for mm in (open_mm, 0.0):
            p = subprocess.run([LEROBOT_PY, "-m", "real_robot.arm", "move", "--arm", "1",
                                "--by", "0,0,0,0,0,0", "--grip", str(mm), "--yes"],
                               cwd=REPO, capture_output=True, text=True)
            if p.returncode != 0:
                raise RuntimeError(f"gripper move failed: {(p.stdout + p.stderr)[-300:]}")
            out.append(p.stdout.strip().splitlines()[-1] if p.stdout.strip() else "")
            if mm:
                time.sleep(wait_s)
        return " | ".join(out)

    def hover(self) -> str:
        """Moves the real arm (real_robot.arm hover, staged, motors stay on). Live only."""
        if not self.args.live or self.args.backend != "piper":
            raise RuntimeError("Robot.hover is live-only (piper backend)")
        p = subprocess.run([LEROBOT_PY, "-m", "real_robot.arm", "hover", "--arms", "1", "--yes"],
                           cwd=REPO, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"hover move failed: {(p.stdout + p.stderr)[-300:]}")
        return p.stdout[-300:]


def release(robot, log, why: str, grip_mm: float) -> dict:
    """Live: open the gripper where it is (at the hover), let the object drop, close it."""
    say(f"  opening the gripper to drop what it holds ({why})", "Opening the gripper first...")
    out = robot.release()
    log("release", {"why": why, "gripper_mm": grip_mm, "out": out})
    return robot.snapshot("released")


def move_to_hover(robot, log, why: str, simple: str = "Moving back to the start position...") -> dict:
    """Live: staged move back to the hover (robot.hover), then a fresh snapshot."""
    say(f"  moving the arm back to the hover ({why})", simple)
    out = robot.hover()
    log("hover", {"why": why, "out": out})
    return robot.snapshot("hover")


def show_plan(plan: Plan) -> None:
    if say.simple_mode:
        steps = [s["prompt"] for s in plan.subtasks]
        if len(steps) > 1:
            say(None, "Plan: " + ", then ".join(steps))
        return
    if plan.say:
        print(f"Claude: {plan.say}")
    for i, s in enumerate(plan.subtasks, 1):
        flag = "" if skills.is_trained(s["prompt"]) else "   [untried combination]"
        print(f"  {i}. {s['prompt']}{flag}")


def run_command(command: str, brain, robot: Robot, args, log) -> str:
    """One command start to finish. Returns how it ended: done / question / stopped / declined."""
    snap = robot.snapshot("start")
    dev = snap.get("hover_dev_deg")
    if args.live and args.auto_hover and dev is not None and dev > args.max_start_dev:
        snap = move_to_hover(robot, log, f"{dev:.0f} deg away at the start", "Moving to the start position...")
    start = snap
    plan = brain.plan(command, snap)
    log("plan", asdict(plan))
    if plan.question:
        ask(plan.question)
        return "question"
    show_plan(plan)
    if not plan.subtasks:
        return "done"
    if not args.yes and input("Run it? [Enter = yes, n = no] ").strip().lower() not in ("", "y", "yes"):
        return "declined"

    history: list[dict] = []
    replans, runs, i, tries = 0, 0, 0, 0
    while i < len(plan.subtasks):
        prompt = plan.subtasks[i]["prompt"]
        dev = snap.get("hover_dev_deg")
        if dev is not None and dev > args.max_start_dev:
            # Every demo starts near the hover (max 28 deg), and the hover stop only
            # means "done" if the arm started there. Happens after a timeout.
            msg = (f"arm is {dev:.0f} deg from the hover pose (limit {args.max_start_dev:g}); "
                   "move it back to hover before the next subtask")
            if args.live and args.auto_hover:
                snap = move_to_hover(robot, log, f"{dev:.0f} deg away")
            elif args.live:
                say(f"  {msg}. Stopping.", "The arm is away from the start position. Stopping.")
                log("stop", {"reason": "off_hover", "hover_dev_deg": dev})
                return "stopped"
            say(f"  warning: {msg} (dry run, continuing)")
        grip = snap.get("gripper_mm")
        # The subtask before this one in the current plan (None for its first step); on a retry,
        # this same prompt. Agent notes in history ("(agent) ...") are not subtasks.
        real = [h["prompt"] for h in history if not h["prompt"].startswith("(agent)")]
        prev = (real[-1] if real else None) if (i > 0 or tries) else None
        if grip is not None and grip > args.release_mm and not skills.may_start_holding(prompt, prev):
            # Every skill was learned starting empty-handed: a retry with the object still in
            # the jaws can't let go of it (2026-11-24, Rubik's cube). With a put-down skill,
            # replan so pi0.5 sets the object down (opening the gripper at the hover drops it
            # from ~20 cm); without one, or out of replans, drop it and start clean.
            why = f"gripper at {grip:.0f} mm before '{prompt}'"
            if "put_down" in skills.ENABLED and replans < args.replans:
                replans += 1
                history.append({"prompt": f"(agent) did not run '{prompt}'", "run": "skipped",
                                "success": False,
                                "observation": why + ": the arm is still holding an object, and that skill "
                                "must start empty-handed. Set the held object down first."})
                if args.live and args.auto_hover and (snap.get("hover_dev_deg") or 0) > args.home_dev:
                    snap = move_to_hover(robot, log, "holding an object, before setting it down")
                say(f"  {why}: still holding something, replanning to set it down",
                    "Still holding something. Making a plan to set it down...")
                plan = brain.plan(command, snap, history)
                log("replan", {**asdict(plan), "why": why})
                if plan.question:
                    ask(plan.question)
                    return "question"
                if not plan.subtasks:
                    say("  the new plan is empty. Stopping.", "Stopped.")
                    return "stopped"
                show_plan(plan)
                i, tries = 0, 0
                continue
            if args.live and args.auto_hover:
                if (snap.get("hover_dev_deg") or 0) > args.home_dev:
                    snap = move_to_hover(robot, log, "to drop the held object")
                snap = release(robot, log, why, grip)
                history.append({"prompt": "(agent) opened the gripper at the hover", "run": "release",
                                "success": True, "observation": why + "; dropped what it held"})
            elif args.live:
                say(f"  {why}: the skill needs an empty gripper. Stopping.",
                    "The gripper is holding something. Stopping.")
                log("stop", {"reason": "holding", "gripper_mm": grip})
                return "stopped"
            else:
                say(f"  warning: {why}; live it would be dropped first (dry run, continuing)")
        runs += 1
        n = len(plan.subtasks)
        label = ("Retrying: " if tries else f"Step {i + 1}/{n}: " if n > 1 else "Doing: ") + prompt
        say(f"> {i + 1}/{n}: {prompt}" + (" (retry)" if tries else ""))
        t0 = time.time()
        with Spinner(label, on=say.simple_mode):
            run = robot.subtask(prompt, runs, tries)
        say(f"  run: {run['status']} in {time.time() - t0:.0f} s")
        after = robot.snapshot(f"after{runs:02d}")
        v = brain.check(command, plan, i, snap, after, run, history)
        say(f"  check: {'ok' if v.success else 'not done'}: {v.observation} -> {v.next}",
            None if v.success else "  That didn't work.")
        if v.say:
            say(f"Claude: {v.say}")
        history.append({"prompt": prompt, "run": run["status"], "success": v.success,
                        "observation": v.observation})
        log("step", {"prompt": prompt, "run": run, "verdict": asdict(v)})
        snap = after
        if v.next == "next":
            i, tries = i + 1, 0
        elif v.next == "retry" and tries < args.retries:
            tries += 1
        elif v.next == "replan" and replans < args.replans:
            replans += 1
            say(None, "Making a new plan...")
            plan = brain.plan(command, snap, history)
            log("replan", asdict(plan))
            if plan.question:
                ask(plan.question)
                return "question"
            show_plan(plan)
            if not args.yes and input("Run the new plan? [Enter = yes, n = no] ").strip().lower() \
                    not in ("", "y", "yes"):
                return "declined"
            i, tries = 0, 0
        else:
            say("stopping this command", "Stopped.")
            return "stopped"
    if not history:
        return "done"
    f = brain.final(command, start, snap, history)
    log("final", asdict(f))
    say(f"final check: {'DONE' if f.done else 'NOT DONE'}: {f.observation}",
        "Done." if f.done else "Not done.")
    if f.say:
        say(f"Claude: {f.say}")
    if not f.done:
        return "not_done"
    # Done: back to the hover (the home pose every demo starts and ends at), so the arm
    # is out of the scene and ready for the next command
    dev = snap.get("hover_dev_deg")
    if args.live and args.auto_hover and (dev is None or dev > args.home_dev):
        move_to_hover(robot, log, "task done, going home" if dev is None
                      else f"task done, {dev:.0f} deg from home", "Returning to the start position...")
    return "done"


def ask(question: str) -> None:
    """A question back (Claude), or the router with no fallback saying it can't map the command."""
    if question.startswith("Couldn't map"):
        say(question, f'Sorry, I don\'t know that command. Try something like "{EXAMPLES[0]}".')
    else:
        say(f"Claude asks: {question}", f"Question: {question}")


# A server started on a socket path unlinks whatever is there, so the generalist
# gets its own path instead of the default one the cube server is using.
GENERALIST_SOCK = os.path.expanduser("~/.cache/real_robot/generalist.sock")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="merged pi0.5 checkpoint the policy server runs")
    ap.add_argument("--text", help="one command, then exit (default: prompt for commands)")
    ap.add_argument("--live", action="store_true", help="actually move the arm")
    ap.add_argument("--yes", action="store_true", help="run plans without asking")
    ap.add_argument("--brain", choices=["claude-code", "claude", "scripted", "router"], default="claude-code",
                    help="claude-code: headless `claude -p` (logged-in account); claude: the API; "
                         "scripted: no Claude")
    ap.add_argument("--router-fallback", default="claude-code", choices=["claude-code", "claude", "none"],
                    help="--brain router: who plans commands the router can't map")
    ap.add_argument("--router-check", action="store_true",
                    help="--brain router: the fallback (Claude) also checks routed subtasks (default: hover/ended only)")
    ap.add_argument("--model", default=None, help=f"Claude model (claude-code default {CODE_MODEL}; "
                                                   f"API default {MODEL})")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--voice", action="store_true", help="speak commands (push to talk, Whisper)")
    ap.add_argument("--mic", default=setting("MIC") or None, help="PulseAudio input for --voice (python -m voice_agent.speech --list)")
    ap.add_argument("--whisper-model", default=setting("WHISPER_MODEL"))
    ap.add_argument("--no-auto-hover", dest="auto_hover", action="store_false",
                    help="live: stop instead of moving an arm that is off the hover back to it")
    ap.add_argument("--backend", default="piper", choices=["piper", "mock"])
    ap.add_argument("--config", default="real_robot/configs/piper_1_clamp.json",
                    help="piper_1_banana.json (30 Hz, gripper 0..1, what the generalist data was "
                         "converted with) plus clamp_jumps: an over-limit step is rate-limited "
                         "instead of aborting the run (2026-11-24). piper_1_banana.json aborts.")
    ap.add_argument("--policy-server", default=GENERALIST_SOCK,
                    help="policy server socket (not the default policy.sock: the cube server owns it)")
    ap.add_argument("--noise-seed", type=int, default=0,
                    help="must match the server (make policy-server passes NOISE_SEED, default 0)")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="per subtask; default: skills.MAX_STEPS for push / put down / stack, else 1800 "
                         "(~60 s at speed 1; 30 s cut off slow cube and orange runs, 2026-11-24)")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--grip-effort", type=int, default=None)
    ap.add_argument("--max-start-dev", type=float, default=30.0,
                    help="live: stop instead of starting a subtask when J2-J6 are further than "
                         "this from the hover (deg); demos start within 28")
    ap.add_argument("--home-dev", type=float, default=3.0,
                    help="live: after a command is done the arm returns to the hover unless "
                         "J2-J6 are already within this (deg)")
    ap.add_argument("--release-mm", type=float, default=15.0,
                    help="live: before a subtask, a gripper wider than this (mm) is holding "
                         "something: move to the hover, open, close (skills start empty-handed)")
    ap.add_argument("--retries", type=int, default=1, help="per subtask")
    ap.add_argument("--replans", type=int, default=2, help="per command")
    ap.add_argument("--log-root", default=os.path.join(REPO, "voice_agent", "logs"))
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="show every detail (plans, checks, timings, the runner's output); default: short lines")
    return ap


def main(argv=None, brain=None, robot_cls=Robot) -> int:
    args = build_parser().parse_args(argv)
    say.simple_mode = not args.verbose
    if brain is None:
        brain = {"claude": lambda: ClaudeBrain(args.model or MODEL, args.effort),
                 "claude-code": lambda: ClaudeCodeBrain(args.model, args.effort),
                 "scripted": ScriptedBrain,
                 "router": lambda: RouterBrain(
                     None if args.router_fallback == "none" else
                     (ClaudeBrain(args.model or MODEL, args.effort) if args.router_fallback == "claude"
                      else ClaudeCodeBrain(args.model, args.effort)),
                     check_with_fallback=args.router_check,
                     log=print if args.verbose else (lambda *_: None))}[args.brain]()
    ears = None
    if args.voice and not args.text:
        from . import speech

        speech.ensure_cuda_libs()  # may re-exec this process with cuDNN on LD_LIBRARY_PATH
        stt = speech.Transcriber(args.whisper_model)
        ears = (speech.PushToTalk(args.mic), stt)
    model = getattr(brain, "model", None)
    if args.verbose:  # settings banner only with --verbose
        say.note(f"voice agent: brain {args.brain}" + (f" ({model}, effort {args.effort})" if args.brain != "scripted" else "")
              + f", {'LIVE' if args.live else 'dry run (arm does not move)'}"
              + (", no confirmations" if args.yes else "")
              + (f", voice (whisper {args.whisper_model} on {ears[1].device})" if ears else "")
              + f", checkpoint {args.ckpt}")
    say(None, ("Robot ready" if args.live else "Robot ready (dry run: the arm will not move)")
        + ". Try: " + ", ".join(f'"{e}"' for e in EXAMPLES))

    while True:
        if args.text:
            command = args.text
        elif ears:
            try:
                kind, val = (ears[0].listen("\nPress Enter to speak (or type a command, q to quit): ",
                                            "Listening... press Enter to finish. ")
                             if say.simple_mode else ears[0].listen("\n[Enter] to talk, or type a command (q quits)> "))
            except RuntimeError as e:
                say(f"  {e}", "No sound recorded. Check the microphone and try again.")
                continue
            if kind == "quit":
                return 0
            if kind == "audio":
                t0 = time.time()
                val = ears[1](val)
                say(f"  heard: \"{val}\" ({time.time() - t0:.1f} s)", f'Heard: "{val}"' if val else
                    "Didn't catch that. Try again.")
                if not val:
                    continue
            command = val
        else:
            command = input("\nType a command (empty to quit): " if say.simple_mode
                            else "\ncommand (empty to quit)> ").strip()
        if not command:
            return 0
        log_dir = os.path.join(args.log_root, time.strftime("%Y%m%d-%H%M%S"))
        os.makedirs(log_dir, exist_ok=True)
        events = []

        def log(kind, data):
            events.append({"t": time.time(), "kind": kind, "data": data})
            with open(os.path.join(log_dir, "events.json"), "w") as f:
                json.dump({"command": command, "events": events}, f, indent=1)

        log("command", {"text": command, "live": args.live, "ckpt": args.ckpt})
        try:
            outcome = run_command(command, brain, robot_cls(args, log_dir), args, log)
        except KeyboardInterrupt:
            outcome = "interrupted"
            say("\ninterrupted: the arm holds where it stopped", "\nStopped. The arm is holding its position.")
        except Exception as e:  # keep the session alive for the next command
            outcome = "error"
            err = f"{type(e).__name__}: {e}"
            say(f"error: {e}", f"Error: {e}")
        else:
            err = None
        log("end", {"outcome": outcome, **({"error": err} if err else {}),
                    "usage": getattr(brain, "usage", None)})
        if args.verbose or outcome in ("error", "interrupted"):
            say.note(f"[{outcome}] log: {log_dir}")
        if args.text:
            return 0 if outcome in ("done", "question") else 1


if __name__ == "__main__":
    sys.exit(main())
