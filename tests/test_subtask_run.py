"""real_robot.subtask_run (hover stop) and real_robot.snapshot, no hardware."""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from real_robot.config import load_config  # noqa: E402
from real_robot.mapping import real_to_sim  # noqa: E402
from real_robot.piper import HOVER_J2_TO_J6  # noqa: E402
from real_robot.subtask_run import HoverStop, result  # noqa: E402

CONFIG = os.path.join(os.path.dirname(__file__), "..", "real_robot", "configs", "piper_1.json")


class FakePolicy:
    def __init__(self):
        self.calls = []

    def call(self, func_name, **kw):
        self.calls.append(func_name)
        return None

    def close(self):
        self.closed = True


class TestHoverStop(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(CONFIG)
        self.w = HoverStop(FakePolicy(), self.cfg, leave_deg=20, return_deg=10, hold_checks=2)

    def obs(self, j2_to_j6_deg_offset):
        q = np.zeros(7)
        q[0] = np.radians(5)  # base angle does not matter
        q[1:6] = HOVER_J2_TO_J6 + np.radians(j2_to_j6_deg_offset)
        q[6] = 0.03  # holding something
        return {"state": real_to_sim(q, self.cfg).astype(np.float32)}

    def feed(self, offsets):
        for off in offsets:
            self.w.call("update_obs", obs=self.obs(off))
            self.w.call("get_action")

    def test_stops_after_leaving_and_returning(self):
        self.feed([[0, 0, 0, 0, 0], [30, -10, 0, 5, 0], [50, 20, 0, 0, 0]])
        self.assertTrue(self.w.left)
        self.assertFalse(self.w.stop.is_set())
        self.feed([[4, 2, 0, 1, 0]])
        self.assertFalse(self.w.stop.is_set())  # needs two in a row
        self.feed([[3, 1, 0, 0, 0]])
        self.assertTrue(self.w.stop.is_set())
        rep = self.w.report()
        self.assertTrue(rep["back_at_hover"])
        self.assertGreater(rep["max_dev_deg"], 45)

    def test_settle_ignores_swinging_through_the_hover(self):
        # 2026-11-24: carrying the orange to the bowl (next to the base) swung through the
        # hover band, base turning fast; that is not "done" until the arm holds still
        self.w = HoverStop(FakePolicy(), self.cfg, leave_deg=20, return_deg=10, hold_checks=2,
                           settle_deg=2)
        self.feed([[0, 0, 0, 0, 0], [50, 20, 0, 0, 0], [8, 0, 0, 0, 0], [4, 0, 0, 0, 0],
                   [0, 0, 0, 0, 0]])  # 4 deg per check: still moving
        self.assertFalse(self.w.stop.is_set())
        self.feed([[0.5, 0, 0, 0, 0], [0.5, 0, 0, 0, 0]])  # held still near the hover
        self.assertTrue(self.w.stop.is_set())

    def test_starting_at_hover_does_not_stop(self):
        self.feed([[0, 0, 0, 0, 0]] * 10)
        self.assertFalse(self.w.left)
        self.assertFalse(self.w.stop.is_set())

    def test_small_wiggle_does_not_count_as_leaving(self):
        self.feed([[15, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]])
        self.assertFalse(self.w.stop.is_set())

    def test_return_streak_resets_when_it_moves_away(self):
        self.feed([[40, 0, 0, 0, 0], [5, 0, 0, 0, 0], [15, 0, 0, 0, 0], [5, 0, 0, 0, 0]])
        self.assertFalse(self.w.stop.is_set())
        self.feed([[2, 0, 0, 0, 0]])
        self.assertTrue(self.w.stop.is_set())

    def test_calls_pass_through(self):
        self.feed([[0, 0, 0, 0, 0]])
        self.assertEqual(self.w.policy.calls, ["update_obs", "get_action"])
        self.w.close()
        self.assertTrue(self.w.policy.closed)

    def test_result_status(self):
        self.assertEqual(result(0, None)["status"], "timeout")
        self.assertEqual(result(2, self.w)["status"], "failed")
        self.feed([[40, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]])
        self.assertEqual(result(0, self.w)["status"], "done")


class TestSnapshot(unittest.TestCase):
    def test_mock_snapshot_writes_images(self):
        from real_robot import snapshot

        with tempfile.TemporaryDirectory() as d:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = snapshot.main(["--backend", "mock", "--config", CONFIG, "--out", d])
            self.assertEqual(rc, 0)
            line = [l for l in buf.getvalue().splitlines() if l.startswith("SNAPSHOT ")][-1]
            snap = json.loads(line[len("SNAPSHOT "):])
            self.assertEqual(sorted(snap["images"]), ["cam_high", "cam_wrist"])
            for p in snap["images"].values():
                self.assertGreater(os.path.getsize(p), 1000)
            self.assertEqual(len(snap["joints_deg"]), 6)


if __name__ == "__main__":
    unittest.main()
