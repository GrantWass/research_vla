import os
os.environ["VOICE_SKILLS"] = "all"  # the full set, whatever rig.env says
"""voice_agent router: commands that map to trained prompts skip Claude; anything unclear goes to Claude."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from voice_agent import skills
from voice_agent.brain import Plan, RouterBrain
from voice_agent.router import route

ROUTED = {
    "pick up the duck": ["pick up the duck"],
    "Grab the rubber duck, please.": ["pick up the duck"],
    "lift the orange": ["pick up the orange"],
    "can you pick up the rubik's cube": ["pick up the rubik's cube"],
    "put the cube in the bowl": ["put the rubik's cube in the bowl"],
    "place the squishy ball into the bowl": ["put the blue needoh in the bowl"],
    "put the blue squishy in the bowl": ["put the blue needoh in the bowl"],
    "put the blue cube next to the duck": ["put the blue needoh next to the duck"],
    "put the blue cub in the bowl": ["put the blue needoh in the bowl"],
    "put the cube next to the blue cube": ["put the rubik's cube next to the blue needoh"],
    "drop the yellow duck in the bowl": ["put the duck in the bowl"],
    "take the orange out of the bowl": ["take the orange out of the bowl"],
    "remove the orange from the bowl": ["take the orange out of the bowl"],
    "get the orange out of the bowl": ["take the orange out of the bowl"],
    "push the cube left": ["push the rubik's cube left"],
    "push the rubiks cube to the right": ["push the rubik's cube right"],
    "shove the duck forward": ["push the duck forward"],
    "push the bowl back": ["push the bowl back"],
    "push the needoh left": ["push the blue needoh left"],
    "move the duck right": ["push the duck right"],
    "put the needoh next to the orange": ["put the blue needoh next to the orange"],
    "place the orange beside the duck": ["put the orange next to the duck"],
    "put down the duck": ["put down the duck"],
    "set the needoh down on the table": ["put down the blue needoh"],
    "drop the orange": ["put down the orange"],
    "put the duck in the bowl and then put the needoh on top of it":
        ["put the duck in the bowl and then put the blue needoh on top of it"],
    "put the needoh on top of the duck in the bowl":
        ["put the duck in the bowl and then put the blue needoh on top of it"],
    "pick up the duck then put it down": ["pick up the duck", "put down the duck"],
    "pick up the duck carefully": ["pick up the duck"],
    "gently push the cube to the left": ["push the rubik's cube left"],
    "next to the orange, put the needoh": ["put the blue needoh next to the orange"],
    "into the bowl with the duck": None,
    "the duck, put it in the bowl please": ["put the duck in the bowl"],
    "slowly grab the little rubber duck": ["pick up the duck"],
    "out of the bowl take the orange": ["take the orange out of the bowl"],
    "stack the needoh on the duck in the bowl": ["put the duck in the bowl and then put the blue needoh on top of it"],
    "put the duck in the red bowl": ["put the duck in the bowl"],
    "pick up the orange then put the duck in the bowl": ["pick up the orange", "put the duck in the bowl"],
    "push the cube left; push the cube right": ["push the rubik's cube left", "push the rubik's cube right"],
}

TO_CLAUDE = [
    "push the duck",                      # no direction
    "push the duck away from me",         # direction not trained
    "clean up the table",                 # not a skill
    "put everything in the bowl",         # needs a plan
    "swap the duck and the orange",
    "put the banana in the bowl",         # not on the rig
    "don't pick up the duck",             # negation
    "pick up the duck if it is upright",  # condition
    "put the duck in the bowl near the orange",  # spatial detail the skill can't do
    "put the duck and the orange in the bowl",
    "pick up the duck very very slowly and really carefully please now",  # too much unexplained
    "put the duck in the bowl unless it is wet",
    "pick up the bowl",
    "put the duck next to the duck",
    "",
]


class FakeClaude:
    model = "fake"

    def __init__(self):
        self.calls = []

    def plan(self, command, snap, history=None):
        self.calls.append(("plan", command))
        return Plan(subtasks=[{"prompt": "pick up the duck", "goal": "g"}])

    def check(self, *a):
        self.calls.append(("check",)); return "claude-check"

    def final(self, *a):
        self.calls.append(("final",)); return "claude-final"


class TestRouter(unittest.TestCase):
    def test_routes(self):
        for text, want in ROUTED.items():
            with self.subTest(text=text):
                self.assertEqual(route(text), want)

    def test_falls_back(self):
        for text in TO_CLAUDE:
            with self.subTest(text=text):
                self.assertIsNone(route(text))

    def test_every_routed_prompt_is_allowed(self):
        for want in ROUTED.values():
            for p in want or []:
                self.assertIn(p, skills.PROMPTS)

    def test_trained_phrasings_route(self):
        miss = [t for t in skills.TRAINED if route(t) is None]
        self.assertLessEqual(len(miss), 3, miss)

    def test_router_brain_uses_claude_only_when_needed(self):
        c = FakeClaude()
        b = RouterBrain(c, log=lambda *_: None)
        p = b.plan("grab the duck", {})
        assert [s["prompt"] for s in p.subtasks] == ["pick up the duck"] and c.calls == []
        v = b.check("grab the duck", p, 0, {}, {}, {"status": "done"}, [])
        assert v.success and c.calls == []
        b.plan("clean up the table", {})
        assert c.calls == [("plan", "clean up the table")]
        assert b.check("x", p, 0, {}, {}, {}, []) == "claude-check"

    def test_unfinished_routed_run_goes_to_claude(self):
        c = FakeClaude()
        b = RouterBrain(c, log=lambda *_: None)
        p = b.plan("grab the duck", {})
        assert b.check("grab the duck", p, 0, {}, {}, {"status": "timeout"}, []) == "claude-check"
        assert b.final("grab the duck", {}, {}, []) == "claude-final"  # Claude judged a step: Claude judges the end
        b.plan("grab the duck", {})  # a new command starts on the no-Claude path again
        assert b.final("grab the duck", {}, {}, [{"success": True}]).done and c.calls.count(("final",)) == 1
        v = RouterBrain(None, log=lambda *_: None).check("x", p, 0, {}, {}, {"status": "timeout"}, [])
        assert not v.success and v.next == "retry"  # no Claude: retry (the agent caps it at --retries)


    def test_router_check_flag_and_replan_and_no_fallback(self):
        c = FakeClaude()
        b = RouterBrain(c, check_with_fallback=True, log=lambda *_: None)
        p = b.plan("grab the duck", {})
        assert b.check("grab the duck", p, 0, {}, {}, {}, []) == "claude-check" and ("plan", "grab the duck") not in c.calls
        b.plan("grab the duck", {}, history=[{"prompt": "pick up the duck", "success": False}])
        assert ("plan", "grab the duck") in c.calls  # replans go to Claude
        assert RouterBrain(None, log=lambda *_: None).plan("clean up", {}).question


if __name__ == "__main__":
    unittest.main()
