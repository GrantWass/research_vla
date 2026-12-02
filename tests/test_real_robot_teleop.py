"""Teleop safety: wait for the leader, refuse big start gaps, rate-limit, stop on glitches."""
import os
import sys
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

if np is not None:
    from real_robot.backends import MockBackend
    from real_robot.config import RobotConfig
    from real_robot.piper import PiperLeader
    from real_robot.piper import MotorsTooHot
    from real_robot.recorder import KeyedRecorder, PlanItem, load_plan
    from real_robot.teleop import keyed_session, teleop


class _NS:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class FakeLeaderArm:
    """Broadcast starts only after `start_after` polls, like a teaching arm at rest."""

    def __init__(self, q_deg, start_after=3, partial_polls=0):
        self.q_mdeg = [int(v * 1000) for v in q_deg]
        self.partial_polls = partial_polls
        self.polls, self.start_after, self.grip = 0, start_after, 0

    def GetArmJointCtrl(self):
        self.polls += 1
        live = self.polls > self.start_after
        joints = list(self.q_mdeg) if live else [0] * 6
        if live and self.polls <= self.start_after + self.partial_polls:
            joints[2:] = [0, 0, 0, 0]  # only the 0x155 frame (joints 1-2) has arrived
        return _NS(time_stamp=self.polls if live else 0,
                   joint_ctrl=_NS(**{f"joint_{i + 1}": v for i, v in enumerate(joints)}))

    def GetArmGripperCtrl(self):
        return _NS(gripper_ctrl=_NS(grippers_angle=self.grip))


@unittest.skipIf(np is None, "numpy not installed")
class TestTeleop(unittest.TestCase):
    def setUp(self):
        self.cfg = RobotConfig(arms={"arm": "x"}, control_hz=50)
        self.robot = MockBackend(self.cfg, lag=1.0)

    def leader(self, q_deg, **kw):
        return PiperLeader("x", sdk_factory=lambda can: FakeLeaderArm(q_deg, **kw))

    def run_teleop(self, leader, seconds=0.05):
        return teleop(leader, self.robot, self.cfg, seconds, self.cfg.control_hz,
                      sleep=lambda s: None, log=lambda *a: None)

    def test_waits_for_broadcast_then_follows(self):
        self.robot.q[:] = np.radians([5, 10, -10, 0, 20, 0, 0])
        lead = self.leader([8, 12, -12, 2, 22, 1])
        s = self.run_teleop(lead, seconds=0.2)
        self.assertEqual(s["status"], "ok")
        np.testing.assert_allclose(np.degrees(self.robot.q[:6]), [8, 12, -12, 2, 22, 1], atol=0.5)
        self.assertGreater(lead.arm.polls, 3)  # never targeted the pre-broadcast zeros

    def test_partial_first_broadcast_is_not_a_target(self):
        # Follower at zeros; leader's real wrist is at 20 deg but its first
        # frames only carry joints 1-2, so joints 3-6 read 0 for a while.
        self.robot.q[:] = np.zeros(7)
        lead = self.leader([0, 0, 0, 0, 20, 0], partial_polls=5)
        s = self.run_teleop(lead, seconds=0.2)
        self.assertEqual(s["status"], "ok")
        np.testing.assert_allclose(np.degrees(self.robot.q[4]), 20, atol=0.5)

    def test_refuses_large_start_gap(self):
        self.robot.q[:] = np.radians([-90, 0, 0, 0, 20, 0, 0])
        with self.assertRaisesRegex(RuntimeError, "differ"):
            self.run_teleop(self.leader([0, 0, 0, 0, 20, 0]))
        self.assertEqual(len(self.robot.commands), 0)

    def test_rate_limited_per_step(self):
        self.robot.q[:] = np.zeros(7)
        self.run_teleop(self.leader([20, 0, 0, 0, 0, 0]), seconds=0.2)
        steps = np.diff(np.asarray(self.robot.commands)[:, 0])
        self.assertLessEqual(np.max(np.abs(steps)), 0.05 + 1e-9)  # default max_step_delta

    def test_on_step_true_ends_session(self):
        self.robot.q[:] = np.zeros(7)
        calls = []
        s = teleop(self.leader([1, 0, 0, 0, 0, 0]), self.robot, self.cfg, 10, self.cfg.control_hz,
                   on_step=lambda *a: calls.append(a) or len(calls) >= 3,
                   sleep=lambda s: None, log=lambda *a: None)
        self.assertEqual((s["status"], s["steps"], len(calls)), ("ok", 3, 3))
        self.assertGreater(self.robot.held, 0)

    def test_stops_on_leader_glitch(self):
        self.robot.q[:] = np.zeros(7)
        lead = self.leader([1, 0, 0, 0, 0, 0])
        base = lead.arm.GetArmJointCtrl
        t_glitch = time.monotonic() + 0.4  # after startup has settled

        def glitch():
            m = base()
            if time.monotonic() > t_glitch:
                m.joint_ctrl.joint_1 = 90000
            return m
        lead.arm.GetArmJointCtrl = glitch
        s = self.run_teleop(lead, seconds=10)
        self.assertIn("jumped", s["status"])
        self.assertGreater(self.robot.held, 0)


class SessionArm(MockBackend if np is not None else object):
    """MockBackend with the power controls keyed_session uses; logs them."""

    def __init__(self, cfg, name, calls, hot=False, temp_c=35.0):
        super().__init__(cfg, lag=1.0)
        self.name, self.calls, self.hot, self.on, self.temp_c = name, calls, hot, True, temp_c

    def max_motor_c(self):
        return self.temp_c

    def hover(self, log=print, order="proximal"):
        self.calls.append((self.name, "hover"))

    def command_joints(self, q):
        self.grips = getattr(self, "grips", []) + [round(float(q[6]), 3)]
        super().command_joints(q)

    def motors_on(self):
        return self.on

    def control_problems(self):
        return list(getattr(self, "problems", []))

    def check_motors(self, log=print):
        self.calls.append((self.name, "check"))
        if self.hot:
            raise MotorsTooHot(f"{self.name} J5 at 67 C")

    def enable(self):
        self.calls.append((self.name, "enable"))
        self.on = True

    def home(self, log=print):
        self.calls.append((self.name, "home"))

    def park(self, log=print):
        self.calls.append((self.name, "park"))
        self.on = False


class TeachingArm(FakeLeaderArm):
    def __init__(self, q_deg, calls):
        super().__init__(q_deg)
        self.calls = calls

    def MasterSlaveConfig(self, mode, *a):
        self.calls.append(("leader", hex(mode)))


class ScriptedKeys:
    """get() returns the script in order (None = no key on that poll), then None."""

    def __init__(self, script):
        self.script = list(script)

    def get(self):
        return self.script.pop(0) if self.script else None


class SessionDataset:
    def __init__(self):
        self.buffer, self.episodes = [], []

    def add_frame(self, f):
        self.buffer.append(f)

    def save_episode(self, parallel_encoding=True):
        self.episodes.append(self.buffer)
        self.buffer = []

    def clear_episode_buffer(self):
        self.buffer = []

    def finalize(self):
        pass


@unittest.skipIf(np is None, "numpy not installed")
class TestKeyedSession(unittest.TestCase):
    """make record: arms parked between episodes; Space powers up and records."""

    def setUp(self):
        self.cfg = RobotConfig(arms={"arm": "x"}, control_hz=50)
        self.calls = []
        self.ds = SessionDataset()

    def run_session(self, script, hot=False, hover=False, temp_c=35.0, start_holding=False,
                    plan=None):
        robot = SessionArm(self.cfg, "close", self.calls, hot=hot, temp_c=temp_c)
        far = SessionArm(self.cfg, "far", self.calls)
        leader = PiperLeader("x", sdk_factory=lambda can: TeachingArm([0] * 6, self.calls))
        keys = ScriptedKeys(script)
        rec = KeyedRecorder(self.ds, robot, self.cfg, "stack", fps=50, key_source=keys.get,
                            log=lambda *a: None, plan=plan)
        self.robot = robot
        with mock.patch("real_robot.teleop.HAND_CLOSE_S", 0.0):
            keyed_session(robot, far, leader, self.cfg, rec, keys, hz=200.0, log=lambda *a: None,
                          hover=hover, start_holding=start_holding)
        rec.close()
        return rec

    def test_space_powers_up_records_then_parks(self):
        rec = self.run_session([" ", None] + [None] * 10 + ["\n", "q"])
        self.assertEqual(len(self.ds.episodes), 1)
        self.assertGreater(len(self.ds.episodes[0]), 5)
        self.assertEqual(rec.saved, 1)
        c = self.calls
        self.assertCountEqual(c[:2], [("close", "park"), ("far", "park")])  # parked at start
        i_enable, i_teach = c.index(("close", "enable")), c.index(("leader", "0xfa"))
        self.assertLess(c.index(("close", "check")), i_enable)  # motors checked first
        self.assertLess(c.index(("far", "home")), i_teach)      # homed before going limp
        tail = c[c.index(("leader", "0xfc")):]
        self.assertIn(("close", "park"), tail)  # parked after the episode
        self.assertIn(("far", "park"), tail)

    def test_hot_motor_refuses_to_start(self):
        rec = self.run_session([" ", "q"], hot=True)
        self.assertNotIn(("close", "enable"), self.calls)
        self.assertNotIn(("leader", "0xfa"), self.calls)
        self.assertEqual(rec.saved, 0)

    def test_r_discards_and_parks_ready_for_space(self):
        rec = self.run_session([" ", None] + [None] * 10 + ["r", " ", None] + [None] * 10 + ["\n", "q"])
        self.assertEqual((rec.saved, rec.discarded), (1, 1))
        self.assertEqual(self.calls.count(("leader", "0xfa")), 2)

    def test_hover_holds_between_episodes(self):
        rec = self.run_session([" ", None] + [None] * 10 + ["\n", "q"], hover=True)
        self.assertEqual(rec.saved, 1)
        c = self.calls
        self.assertNotIn(("close", "park"), c)  # never parked: q leaves the final park to keyed_main
        self.assertCountEqual(c[:2], [("far", "hover"), ("close", "hover")])  # hovering at start
        i_teach = c.index(("leader", "0xfa"))
        self.assertIn(("far", "hover"), c[2:i_teach])  # hovered again before going limp
        tail = c[c.index(("leader", "0xfc")):]
        self.assertIn(("close", "hover"), tail)  # back to hover after the episode
        self.assertIn(("far", "hover"), tail)

    def test_start_holding_opens_then_closes_before_recording(self):
        rec = self.run_session([" ", " ", None] + [None] * 10 + ["\n", "q"], hover=True,
                               start_holding=True)
        self.assertEqual(rec.saved, 1)
        self.assertEqual(self.robot.grips[:2], [0.08, 0.0])  # opened for the object, closed on Space
        self.assertGreater(len(self.ds.episodes[0]), 5)

    def test_start_holding_q_skips_the_episode(self):
        rec = self.run_session([" ", "q", "q"], hover=True, start_holding=True)
        self.assertEqual(rec.saved, 0)
        self.assertNotIn(("leader", "0xfa"), self.calls)  # never went limp
        self.assertEqual(self.robot.grips, [0.08, 0.0])

    def test_plan_records_each_prompt_in_order(self):
        plan = [PlanItem("push the duck right"), PlanItem("put down the duck", hold=True),
                PlanItem("push the duck left")]
        ep = [None] * 10 + ["\n"]
        # item 1; item 2 (Space, load, Space) discarded with r, then again; item 3; ends itself
        script = ([" ", None] + ep + [" ", " ", None] + [None] * 10 + ["r"]
                  + [" ", " ", None] + ep + [" ", None] + ep)
        rec = self.run_session(script, hover=True, plan=plan)
        self.assertEqual((rec.saved, rec.discarded), (3, 1))
        tasks = [e[0]["task"] for e in self.ds.episodes]
        self.assertEqual(tasks, ["push the duck right", "put down the duck", "push the duck left"])
        self.assertTrue(rec.done())
        self.assertEqual(self.robot.grips.count(0.08), 2)  # opened only for the held item (twice: r)

    def test_arms_move_at_once(self):
        from real_robot.teleop import at_once
        import threading
        both = threading.Barrier(2, timeout=2)  # each move waits for the other to start
        at_once(both.wait, both.wait)  # one after the other would time out (BrokenBarrierError)

    def test_at_once_reraises_after_both_finish(self):
        from real_robot.teleop import at_once
        done = []

        def bad():
            raise RuntimeError("enable failed")
        with self.assertRaises(RuntimeError):
            at_once(bad, lambda: (time.sleep(0.1), done.append(1)))
        self.assertEqual(done, [1])  # the other arm's move was not abandoned

    def test_drag_teach_leader_refuses_to_start(self):
        robot = SessionArm(self.cfg, "close", self.calls)
        far = SessionArm(self.cfg, "far", self.calls)
        far.problems = ["arm is in drag-teach mode and ignores commands: press the teach button"]
        leader = PiperLeader("x", sdk_factory=lambda can: TeachingArm([0] * 6, self.calls))
        keys = ScriptedKeys([" ", "q"])
        rec = KeyedRecorder(self.ds, robot, self.cfg, "stack", fps=50, key_source=keys.get,
                            log=lambda *a: None)
        msgs = []
        keyed_session(robot, far, leader, self.cfg, rec, keys, hz=200.0, log=msgs.append, hover=True)
        self.assertNotIn(("leader", "0xfa"), self.calls)
        self.assertTrue(any("drag-teach" in m for m in msgs))

    def test_tee_log_stamps_lines(self):
        import io
        import tempfile
        from real_robot.teleop import TeeLog
        path = tempfile.mktemp(suffix=".log")
        out = io.StringIO()
        tee = TeeLog(out, path)
        tee.write("hover\nepisode 1: RE")
        tee.write("CORDING\n")
        tee.file.close()
        self.assertEqual(out.getvalue(), "hover\nepisode 1: RECORDING\n")
        lines = open(path).read().splitlines()
        os.unlink(path)
        self.assertEqual([l[9:] for l in lines], ["hover", "episode 1: RECORDING"])

    def test_load_plan(self):
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("# round 2\npush the duck right||front-left, alone\n\n"
                    "put down the duck|hold\n")
        items = load_plan(f.name)
        os.unlink(f.name)
        self.assertEqual(items, [PlanItem("push the duck right", False, "front-left, alone"),
                                 PlanItem("put down the duck", True, "")])

    def test_hover_parks_to_cool_when_hot(self):
        rec = self.run_session(["q"], hover=True, temp_c=58.0)
        self.assertEqual(rec.saved, 0)
        self.assertNotIn(("close", "hover"), self.calls)
        self.assertIn(("close", "park"), self.calls)
        self.assertIn(("far", "park"), self.calls)

    def test_hover_too_hot_to_start_parks(self):
        self.run_session([" ", "q"], hover=True, hot=True)
        self.assertNotIn(("leader", "0xfa"), self.calls)
        self.assertIn(("close", "park"), self.calls)  # hovering arms park to cool


@unittest.skipIf(np is None, "numpy not installed")
class TestHoverPose(unittest.TestCase):
    def test_hover_inside_firmware_range_near_leader_rest_wrist(self):
        from real_robot.piper import HOVER_J2_TO_J6
        self.assertGreater(HOVER_J2_TO_J6[0], 0)  # J2 >= 0 and J3 <= 0: inside the firmware's range
        self.assertLess(HOVER_J2_TO_J6[1], 0)
        # J5 near where the far arm's handle rests on the base (~21 deg): rising from
        # the fold barely turns the wrist toward the base
        self.assertLess(abs(np.degrees(HOVER_J2_TO_J6[3]) - 21.0), 3.0)

if __name__ == "__main__":
    unittest.main()
