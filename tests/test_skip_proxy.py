"""real_robot.skip_proxy judge logic, no model or arm."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from real_robot.skip_proxy import Judge  # noqa: E402


def chunk(n=50, grip=1.2):  # policy gripper units (~0 closed .. ~1.4 open)
    c = np.zeros((n, 7)); c[:, 0] = np.linspace(0, 0.49, n); c[:, 6] = grip
    return c


class TestJudge(unittest.TestCase):
    def test_no_chunk_calls(self):
        self.assertFalse(Judge().decide(np.zeros(7), 0.0)[0])

    def test_on_plan_skips_then_age_cap(self):
        j = Judge(kmax=1); j.fresh(chunk(), 0.0)
        st = np.zeros(7); st[0] = chunk()[5, 0]  # where the plan put the arm after 6 steps at 30 Hz
        skip, info = j.decide(st, 6 / 30)
        self.assertTrue(skip, info)
        j.age += 1
        self.assertFalse(j.decide(st, 6 / 30)[0])  # one reuse only at kmax 1

    def test_off_plan_calls(self):
        j = Judge(); j.fresh(chunk(), 0.0)
        st = np.zeros(7); st[0] = 0.5
        self.assertFalse(j.decide(st, 6 / 30)[0])

    def test_planned_gripper_move_calls(self):
        c = chunk(); c[6:12, 6] = np.linspace(1.2, 0.0, 6)
        j = Judge(); j.fresh(c, 0.0)
        st = np.zeros(7); st[0] = c[5, 0]
        self.assertFalse(j.decide(st, 6 / 30)[0])

    def test_reused_keeps_length_and_starts_now(self):
        c = chunk(); j = Judge(); j.fresh(c, 0.0)
        out = j.reused(10 / 30)
        self.assertEqual(out.shape, c.shape)
        np.testing.assert_allclose(out[0], c[10]); np.testing.assert_allclose(out[-1], c[-1])
        self.assertEqual(j.age, 1)

    def test_used_up_chunk_calls(self):
        j = Judge(); j.fresh(chunk(n=10), 0.0)
        self.assertFalse(j.decide(np.zeros(7), 9 / 30)[0])


if __name__ == "__main__":
    unittest.main()
