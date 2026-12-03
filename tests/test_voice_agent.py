import os
os.environ["VOICE_SKILLS"] = "all"  # the full set, whatever rig.env says
"""voice_agent: skills, Claude request/response handling, agent loop. No API calls, no robot."""
import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
# Never reach the real arm: any real_robot subprocess the agent starts by mistake runs
# /bin/false instead (2026-11-24, a test reached real_robot.arm hover and moved the arm).
os.environ["LEROBOT_PY"] = "/bin/false"

from voice_agent import agent, skills  # noqa: E402
from voice_agent.brain import Final, ClaudeBrain, Plan, ScriptedBrain, Verdict, plan_schema  # noqa: E402


class TestSkills(unittest.TestCase):
    def test_prompts_unique_and_mapped_targets_trained(self):
        self.assertEqual(len(skills.PROMPTS), len(set(skills.PROMPTS)))
        for src, dst in skills.TO_TRAINED.items():
            self.assertIn(src, skills.PROMPTS)
            self.assertIn(dst, skills.TRAINED)

    def test_trained_vs_held_out(self):
        for p in ["put the duck in the bowl", "pick up the duck", "push the bowl back",
                  "put the blue needoh next to the orange", "take the orange out of the bowl"]:
            self.assertTrue(skills.is_trained(p), p)
        # held out of runs 1-4, recorded for run 6 (generalist_v3_pi05)
        for p in ["put the orange in the bowl", "pick up the blue needoh",
                  "take the duck out of the bowl", "put the rubik's cube next to the duck"]:
            self.assertIn(p, skills.PROMPTS)
            self.assertTrue(skills.is_trained(p), p)
        # still never recorded: valid but untried
        for p in ["put the orange next to the bowl"]:
            self.assertIn(p, skills.PROMPTS)
            self.assertFalse(skills.is_trained(p), p)
        # round 2: pushes, put downs, stacks (blue needoh mapped to the recorded "needoh")
        for p in ["push the blue needoh left", "push the duck forward", "put down the orange",
                  "put down the blue needoh", "put down the duck",
                  "put the duck in the bowl and then put the blue needoh on top of it"]:
            self.assertTrue(skills.is_trained(p), p)
        self.assertFalse(skills.is_trained("put the duck in the bowl and then put the orange on top of it"))
        self.assertEqual(sum(skills.is_trained(p) for p in skills.PROMPTS), 41)  # runs 1-4 + run 6 phrasings in PROMPTS

    def test_kind_steps_and_holding(self):
        self.assertEqual(skills.max_steps("push the duck left"), 1050)
        self.assertEqual(skills.max_steps("put down the duck"), 900)
        self.assertEqual(skills.max_steps("put the duck in the bowl and then put the blue needoh on top of it"), 2400)
        self.assertIsNone(skills.max_steps("put the duck in the bowl"))
        self.assertIsNone(skills.max_steps("put the duck next to the bowl"))
        self.assertTrue(skills.may_start_holding("put down the duck", None))
        self.assertTrue(skills.may_start_holding("put the duck in the bowl", "pick up the duck"))
        self.assertTrue(skills.may_start_holding("put the orange in the bowl", "take the orange out of the bowl"))
        self.assertFalse(skills.may_start_holding("put the duck in the bowl", "pick up the orange"))
        self.assertFalse(skills.may_start_holding("put the duck in the bowl", "put the duck in the bowl"))
        self.assertFalse(skills.may_start_holding("push the duck left", "pick up the duck"))

    def test_schema_enum_is_the_prompt_list(self):
        s = plan_schema()
        self.assertEqual(s["properties"]["subtasks"]["items"]["properties"]["prompt"]["enum"],
                         skills.PROMPTS)


class FakeMessages:
    def __init__(self, answers):
        self.answers, self.requests = list(answers), []

    def create(self, **kw):
        self.requests.append(kw)
        text = json.dumps(self.answers.pop(0))
        return SimpleNamespace(stop_reason="end_turn", model=kw["model"],
                               content=[SimpleNamespace(type="text", text=text)],
                               usage=SimpleNamespace(input_tokens=10, output_tokens=5))


def fake_client(answers):
    return SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages(answers)))


def snap_with_images(d, tag):
    paths = {}
    for cam in ("cam_high", "cam_wrist"):
        p = os.path.join(d, f"{tag}_{cam}.jpg")
        with open(p, "wb") as f:
            f.write(b"\xff\xd8fakejpeg")
        paths[cam] = p
    return {"images": paths, "joints_deg": [0] * 6, "gripper_mm": 0.0}


class TestClaudeBrain(unittest.TestCase):
    def test_plan_request_and_parse(self):
        client = fake_client([{"subtasks": [{"prompt": "put the duck in the bowl", "goal": "duck in bowl"}],
                               "question": "", "say": "On it."}])
        brain = ClaudeBrain(client=client)
        with tempfile.TemporaryDirectory() as d:
            plan = brain.plan("put the duck in the bowl", snap_with_images(d, "s"))
        self.assertEqual(plan.subtasks[0]["prompt"], "put the duck in the bowl")
        req = client.beta.messages.requests[0]
        self.assertEqual(req["model"], "claude-opus-5-5")
        self.assertEqual(req["output_config"]["format"]["type"], "json_schema")
        self.assertEqual(req["fallbacks"], "default")
        self.assertNotIn("thinking", req)
        self.assertIn("put the duck in the bowl", req["system"])  # skill list is in the prompt
        kinds = [b["type"] for b in req["messages"][0]["content"]]
        self.assertEqual(kinds.count("image"), 2)
        self.assertEqual(req["messages"][0]["content"][-1]["text"], "Command: put the duck in the bowl")

    def test_check_parse_and_refusal(self):
        client = fake_client([{"success": False, "observation": "duck still on table",
                               "next": "retry", "say": "Trying again."}])
        brain = ClaudeBrain(client=client)
        plan = Plan(subtasks=[{"prompt": "put the duck in the bowl", "goal": "g"}])
        with tempfile.TemporaryDirectory() as d:
            v = brain.check("c", plan, 0, snap_with_images(d, "b"), snap_with_images(d, "a"),
                            {"status": "done", "left_hover": True}, [])
        self.assertEqual(v.next, "retry")
        self.assertEqual(len([b for b in client.beta.messages.requests[0]["messages"][0]["content"]
                              if b["type"] == "image"]), 4)

        def refuse(**kw):
            return SimpleNamespace(stop_reason="refusal", stop_details="x", content=[], usage=None,
                                   model="m")
        client.beta.messages.create = refuse
        with self.assertRaises(RuntimeError):
            brain.plan("c", {"images": {}})


class TestGripReport(unittest.TestCase):
    def test_width_and_command_from_trajectory(self):
        import numpy as np
        from real_robot.subtask_run import grip_report

        def report(q_mm, cmd_mm):
            with tempfile.TemporaryDirectory() as d:
                q = np.zeros((20, 7)); c = np.zeros((20, 7))
                q[:, 6], c[:, 6] = q_mm / 1000, cmd_mm / 1000
                np.savez(os.path.join(d, "trajectory.npz"), q_real=q, cmd_real=c)
                return grip_report(d)
        self.assertEqual(report(61, 55), {"grip_mm": 61.0, "grip_cmd_mm": 55.0})
        self.assertEqual(grip_report("/nonexistent"), {})


class TestScriptedBrain(unittest.TestCase):
    def test_split(self):
        b = ScriptedBrain()
        p = b.plan("Put the duck in the bowl, then push the bowl back; pick up the orange.", {})
        self.assertEqual([s["prompt"] for s in p.subtasks],
                         ["put the duck in the bowl", "push the bowl back", "pick up the orange"])
        self.assertTrue(b.plan("dance", {}).question)


class FakeRobot:
    runs: list = []
    hover_dev = 0.0
    dev_after_run = None  # set: where a subtask leaves the arm (deg from the hover)

    def __init__(self, args, log_dir):
        self.n = 0

    grip = 0.3            # gripper reading in snapshots, mm
    grip_after_run = None  # set: a subtask leaves this in the gripper (mm)

    def snapshot(self, label):
        return {"images": {}, "label": label, "hover_dev_deg": FakeRobot.hover_dev,
                "gripper_mm": FakeRobot.grip}

    def release(self):  # never the real arm
        FakeRobot.runs.append("<release>")
        FakeRobot.grip = 0.3
        return "fake release"

    def subtask(self, prompt, n, attempt=0):
        FakeRobot.runs.append(prompt)
        if FakeRobot.dev_after_run is not None:
            FakeRobot.hover_dev = FakeRobot.dev_after_run
        if FakeRobot.grip_after_run is not None:
            FakeRobot.grip = FakeRobot.grip_after_run
        return {"status": FakeRobot.statuses.pop(0), "left_hover": True}

    def hover(self):  # never the real arm: the agent's Robot.hover runs real_robot.arm
        FakeRobot.runs.append("<hover>")
        FakeRobot.hover_dev = 0.0
        return "fake hover"


class ListBrain:
    """Plans from a fixed list; checks from a fixed list of verdicts."""

    def __init__(self, plans, verdicts):
        self.plans, self.verdicts = plans, verdicts

    def plan(self, command, snap, history=None):
        return self.plans.pop(0)

    def check(self, *a):
        return self.verdicts.pop(0)

    def final(self, command, start, end, history):  # judges the end scene: done unless overridden
        return Final(done=True, observation="x")


def P(*prompts):
    return Plan(subtasks=[{"prompt": p, "goal": p} for p in prompts])


def V(nxt, ok=None):
    return Verdict(success=nxt == "next" if ok is None else ok, observation="x", next=nxt)


class TestAgentLoop(unittest.TestCase):
    def run_agent(self, brain, statuses, extra=(), hover_dev=0.0, dev_after_run=None,
                  grip_after_run=None):
        FakeRobot.runs, FakeRobot.statuses = [], list(statuses)
        FakeRobot.hover_dev, FakeRobot.dev_after_run = hover_dev, dev_after_run
        FakeRobot.grip, FakeRobot.grip_after_run = 0.3, grip_after_run
        with tempfile.TemporaryDirectory() as d:
            rc = agent.main(["--ckpt", "x", "--text", "c", "--yes", "--log-root", d, *extra],
                            brain=brain, robot_cls=FakeRobot)
            logs = os.listdir(d)
            events = json.load(open(os.path.join(d, logs[0], "events.json")))
        return rc, FakeRobot.runs, events

    def output(self, extra=()):
        import contextlib
        import io
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                rc, runs, ev = self.run_agent(ListBrain([P("put the duck in the bowl", "push the bowl back")],
                                                        [V("next"), V("retry"), V("next")]),
                                              ["done", "timeout", "done"], extra=extra)
        finally:
            agent.say.simple_mode = True  # module-level: back to the default
        self.assertEqual(rc, 0)
        self.assertEqual(ev["events"][-1]["data"]["outcome"], "done")
        return buf.getvalue()

    def test_default_output_is_short(self):
        out = self.output()
        for line in ["Plan: put the duck in the bowl, then push the bowl back", "Step 1/2: put the duck in the bowl",
                     "That didn't work.", "Retrying: push the bowl back", "Done."]:
            self.assertIn(line, out)
        for detail in ["check:", "  run: ", "final check", "> 1/2", "log:"]:
            self.assertNotIn(detail, out)

    def test_verbose_shows_details(self):
        out = self.output(("--verbose",))
        for line in ["> 1/2: put the duck in the bowl", "check: not done", "final check: DONE", "log:"]:
            self.assertIn(line, out)
        self.assertNotIn("Step 1/2", out)

    def test_two_steps_ok(self):
        rc, runs, ev = self.run_agent(ListBrain([P("put the duck in the bowl", "push the bowl back")],
                                                [V("next"), V("next")]), ["done", "done"])
        self.assertEqual(rc, 0)
        self.assertEqual(runs, ["put the duck in the bowl", "push the bowl back"])
        self.assertEqual(ev["events"][-1]["data"]["outcome"], "done")

    def test_retry_once_then_stop(self):
        rc, runs, ev = self.run_agent(ListBrain([P("pick up the orange")],
                                                [V("retry"), V("retry")]), ["timeout", "timeout"])
        self.assertEqual(rc, 1)
        self.assertEqual(runs, ["pick up the orange"] * 2)
        self.assertEqual(ev["events"][-1]["data"]["outcome"], "stopped")

    def test_replan(self):
        brain = ListBrain([P("put the duck in the bowl", "pick up the orange"), P("pick up the orange")],
                          [V("replan"), V("next")])
        rc, runs, _ = self.run_agent(brain, ["done", "done"])
        self.assertEqual(rc, 0)
        self.assertEqual(runs, ["put the duck in the bowl", "pick up the orange"])

    def test_live_moves_back_to_hover_first(self):
        rc, runs, ev = self.run_agent(ListBrain([P("pick up the orange")], [V("next")]), ["done"],
                                      extra=["--live"], hover_dev=50.0)
        self.assertEqual(runs, ["<hover>", "pick up the orange"])
        self.assertEqual(ev["events"][-1]["data"]["outcome"], "done")

    def test_done_returns_home(self):
        # live and done: the arm left over the bowl goes back to the hover
        rc, runs, ev = self.run_agent(ListBrain([P("put the duck in the bowl")], [V("next")]), ["done"],
                                      extra=["--live"], dev_after_run=40.0)
        self.assertEqual(runs, ["put the duck in the bowl", "<hover>"])
        self.assertEqual(ev["events"][-1]["data"]["outcome"], "done")
        # already at the hover: no move; dry run: never moves
        _, runs, _ = self.run_agent(ListBrain([P("pick up the duck")], [V("next")]), ["done"],
                                    extra=["--live"], dev_after_run=1.0)
        self.assertEqual(runs, ["pick up the duck"])
        _, runs, _ = self.run_agent(ListBrain([P("pick up the duck")], [V("next")]), ["done"],
                                    dev_after_run=40.0)
        self.assertEqual(runs, ["pick up the duck"])

    def test_retry_starts_empty_handed(self):
        # without a put-down skill: the first try ends at the hover still gripping the cube,
        # so drop it, then retry
        saved = skills.ENABLED
        skills.ENABLED = [k for k in saved if k != "put_down"]
        try:
            self._retry_starts_empty_handed()
        finally:
            skills.ENABLED = saved

    def _retry_starts_empty_handed(self):
        rc, runs, ev = self.run_agent(ListBrain([P("put the rubik's cube in the bowl")],
                                                [V("retry"), V("next")]), ["done", "done"],
                                      extra=["--live"], dev_after_run=25.0, grip_after_run=61.0)
        self.assertEqual(runs, ["put the rubik's cube in the bowl", "<hover>", "<release>",
                                "put the rubik's cube in the bowl", "<hover>"])  # then home
        self.assertIn("release", [e["kind"] for e in ev["events"]])
        # dry run: only a warning
        _, runs, _ = self.run_agent(ListBrain([P("put the rubik's cube in the bowl")],
                                              [V("retry"), V("next")]), ["done", "done"],
                                    grip_after_run=61.0)
        self.assertEqual(runs, ["put the rubik's cube in the bowl"] * 2)

    def test_holding_replans_to_set_it_down(self):
        # a failed "next to" leaves the duck in the gripper: no drop from the hover, Claude
        # replans and pi0.5 puts it down, then the placement is retried from empty-handed
        class Grip(FakeRobot):
            def subtask(self, prompt, n, attempt=0):
                out = FakeRobot.subtask(self, prompt, n, attempt)
                FakeRobot.grip = 0.3 if prompt.startswith("put down") else 40.0
                if FakeRobot.runs.count(prompt) > 1:
                    FakeRobot.grip = 0.3  # the second try lets go
                return out

        brain = ListBrain([P("put the duck next to the orange"),
                           P("put down the duck", "put the duck next to the orange")],
                          [V("retry"), V("next"), V("next")])
        FakeRobot.runs, FakeRobot.statuses = [], ["timeout", "timeout", "done"]
        FakeRobot.hover_dev, FakeRobot.dev_after_run = 0.0, None
        FakeRobot.grip, FakeRobot.grip_after_run = 0.3, None
        with tempfile.TemporaryDirectory() as d:
            agent.main(["--ckpt", "x", "--text", "c", "--yes", "--log-root", d, "--live"],
                       brain=brain, robot_cls=Grip)
            ev = json.load(open(os.path.join(d, os.listdir(d)[0], "events.json")))
        self.assertEqual(FakeRobot.runs, ["put the duck next to the orange", "put down the duck",
                                          "put the duck next to the orange"])
        self.assertNotIn("<release>", FakeRobot.runs)
        kinds = [e["kind"] for e in ev["events"]]
        self.assertIn("replan", kinds)
        self.assertEqual(ev["events"][-1]["data"]["outcome"], "done")

    def test_command_may_start_holding(self):
        # first subtask of a command while holding: put down / put in the bowl run as is
        for first in ["put down the duck", "put the duck in the bowl"]:
            _, runs, _ = self.run_agent(ListBrain([P(first)], [V("next")]), ["timeout"],
                                        extra=["--live"], grip_after_run=0.3)
            self.assertEqual(runs, [first])
        self.assertTrue(skills.may_start_holding("put the duck in the bowl", None))
        self.assertFalse(skills.may_start_holding("put the duck next to the orange", None))

    def test_holding_skills_keep_the_object(self):
        # pick then put down / put in the bowl: the object stays in the gripper (round 2)
        for second in ["put down the duck", "put the duck in the bowl"]:
            _, runs, _ = self.run_agent(ListBrain([P("pick up the duck", second)], [V("next"), V("next")]),
                                        ["done", "timeout"], extra=["--live"], grip_after_run=40.0)
            self.assertEqual(runs, ["pick up the duck", second], second)  # no <release> between
        # anything else after a pick still starts empty-handed: without a put-down skill the
        # agent drops the object at the hover ...
        saved = skills.ENABLED
        skills.ENABLED = [k for k in saved if k != "put_down"]
        try:
            _, runs, _ = self.run_agent(ListBrain([P("pick up the duck", "push the orange left")],
                                                  [V("next"), V("next")]), ["done", "timeout"],
                                        extra=["--live"], grip_after_run=40.0)
        finally:
            skills.ENABLED = saved
        self.assertEqual(runs[:3], ["pick up the duck", "<release>", "push the orange left"])
        # ... with one, Claude replans and pi0.5 puts it down first (test_holding_replans_to_set_it_down)

    def test_final_check_decides_outcome(self):
        class NotDone(ListBrain):
            def final(self, *a):
                return Final(done=False, observation="duck still on the table")
        rc, runs, ev = self.run_agent(NotDone([P("put the duck in the bowl")], [V("next")]), ["done"])
        self.assertEqual(ev["events"][-1]["data"]["outcome"], "not_done")
        self.assertEqual(rc, 1)

    def test_live_refuses_to_start_off_hover(self):
        rc, runs, ev = self.run_agent(ListBrain([P("pick up the orange")], []), [],
                                      extra=["--live", "--no-auto-hover"], hover_dev=50.0)
        self.assertEqual(rc, 1)
        self.assertEqual(runs, [])
        self.assertEqual(ev["events"][-1]["data"]["outcome"], "stopped")
        # dry run only warns
        rc, runs, _ = self.run_agent(ListBrain([P("pick up the orange")], [V("next")]), ["done"],
                                     hover_dev=50.0)
        self.assertEqual(runs, ["pick up the orange"])

    def test_question_runs_nothing(self):
        rc, runs, _ = self.run_agent(ListBrain([Plan(question="Which bowl?")], []), [])
        self.assertEqual(rc, 0)
        self.assertEqual(runs, [])

    def test_subtask_argv(self):
        args = agent.build_parser().parse_args(["--ckpt", "CK", "--live"])
        r = agent.Robot(args, "/tmp")
        seen = {}
        r._run = lambda argv, tag, name, echo: seen.setdefault("argv", argv) and {"status": "done"}
        r.subtask("pick up the duck", 1)
        a = seen["argv"]
        self.assertEqual(a[a.index("--max-steps") + 1], "1800")
        self.assertEqual(a[0], "real_robot.subtask_run")
        self.assertEqual(a[a.index("--instruction") + 1], "pick up the yellow duck")
        self.assertIn("--live", a)
        self.assertIn("--yes", a)
        self.assertEqual(a[a.index("--noise-seed") + 1], "0")  # make policy-server default
        self.assertEqual(a[a.index("--config") + 1], "real_robot/configs/piper_1_clamp.json")
        self.assertTrue(a[a.index("--policy-server") + 1].endswith("generalist.sock"))
        dry = agent.build_parser().parse_args(["--ckpt", "CK"])
        r = agent.Robot(dry, "/tmp")
        r._run = lambda argv, tag, name, echo: seen.update(argv=argv) or {"status": "done"}
        r.subtask("pick up the duck", 1)
        self.assertNotIn("--live", seen["argv"])
        self.assertNotIn("--call-seed", seen["argv"])
        r.subtask("pick up the duck", 2, attempt=1)  # a retry gets fresh noise
        self.assertEqual(seen["argv"][seen["argv"].index("--call-seed") + 1], "1")


if __name__ == "__main__":
    unittest.main()
