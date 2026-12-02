"""AgileX Piper over CAN (piper_sdk): the follower backend and the teaching-mode leader."""
from __future__ import annotations

import time

import numpy as np

from .backends import RobotBackend, ease_to
from .cameras import Cameras
from .config import PER_ARM, RobotConfig
from .safety import SafetyFilter

MDEG_PER_RAD = 1000.0 * 180.0 / np.pi  # piper_sdk joints are 0.001 deg
UM_PER_M = 1e6  # piper_sdk gripper stroke is 0.001 mm

# Motor fault flags (piper_sdk FOC_Status) that stop a session. A cooled
# overheat leaves motor_overheating + driver_error latched (far arm J5,
# 2026-10-14/15) until cleared with JointConfig(clear_err=0xAE).
MOTOR_FAULTS = ("voltage_too_low", "motor_overheating", "driver_overcurrent",
                "driver_overheating", "collision_status", "driver_error_status", "stall_status")
COOLED_FAULTS = {"motor_overheating", "driver_error_status"}
# Close arm J5 reached 67 C holding the fold for a long idle (3.1 A,
# 2026-10-15), shortly after the far arm's J5 tripped. Start no session above:
MAX_MOTOR_C = 60.0


class MotorsTooHot(RuntimeError):
    pass


# The folded pose every home() and park() ends in: J2/J3 at the firmware's
# lowest accepted values, J5 at 36.8 deg. This is how the arms park; keep it.
PARK_J2_TO_J6 = np.array([0.0, 0.0, 0.0, 0.642, 0.0])
# Demo recording's start/end pose, held with motors on between episodes: the
# pose the user held the far arm (leader, with a handle) at, gripper ~12 cm
# above the fold and clear of the base (2026-11-19). J4/J6 zeroed.
HOVER_J2_TO_J6 = np.radians([4.5, -20.2, 0.0, 22.0, 0.0])


def piper_sdk_interface(can_name: str):
    from piper_sdk import C_PiperInterface_V2  # lazy: robot PC only

    return C_PiperInterface_V2(can_name)


class PiperBackend(RobotBackend):
    """AgileX Piper arm(s) over CAN via piper_sdk (C_PiperInterface_V2).

    One entry in cfg.arms per arm; a single Piper robot is one arm.

    Real units: joints in rad, gripper stroke in m. API per piper_sdk
    demo/V2 (piper_ctrl_joint.py, piper_read_joint_state.py); verify against
    the installed version (`pip show piper_sdk`) before a live run.
    """

    def __init__(self, cfg: RobotConfig, sdk_factory=None, cameras=None,
                 passive: bool = False):
        # passive: read-only (demo recording while the arms are hand-guided
        # in teach mode); never enables motors and refuses commands.
        self.cfg = cfg
        self.passive = passive
        self.sdk_factory = sdk_factory or piper_sdk_interface
        self.cameras = cameras
        self.arms: dict = {}

    def connect(self, enable_timeout_s: float = 5.0, enable: bool = True) -> None:
        """enable=False connects without powering the motors (enable() later)."""
        for side, can in self.cfg.arms.items():
            arm = self.sdk_factory(can)
            arm.ConnectPort()
            self.arms[side] = arm
        if enable and not self.passive:
            self.enable(enable_timeout_s)
        if self.cameras is None:
            self.cameras = Cameras(self.cfg.cameras, self.cfg.camera_names)

    def enable(self, timeout_s: float = 5.0) -> None:
        if self.passive:
            raise RuntimeError("PiperBackend is passive; refusing to enable")
        for side, arm in self.arms.items():
            deadline = time.monotonic() + timeout_s
            while not arm.EnablePiper():
                if time.monotonic() > deadline:
                    bad = [f"J{m['joint']}: {', '.join(m['faults'])}"
                           for m in self.motor_health() if m["side"] == side and m["faults"]]
                    raise RuntimeError(f"{side} Piper did not enable on {self.cfg.arms[side]}"
                                       + (f" ({'; '.join(bad)})" if bad else ""))
                time.sleep(0.01)

    def motor_health(self) -> list[dict]:
        """Per joint motor: temperatures (deg C, motor and driver), enabled, and
        any fault flags, from the 0x261-0x266 feedback (also while disabled)."""
        out = []
        for side, arm in self.arms.items():
            info = arm.GetArmLowSpdInfoMsgs()
            for j in range(1, 7):
                m = getattr(info, f"motor_{j}")
                flags = vars(m.foc_status)
                out.append({"side": side, "joint": j, "motor_c": int(m.motor_temp),
                            "driver_c": int(m.foc_temp),
                            "enabled": bool(flags.get("driver_enable_status")),
                            "faults": [f for f in MOTOR_FAULTS if flags.get(f)]})
        return out

    def motors_on(self) -> bool:
        return any(m["enabled"] for m in self.motor_health())

    def control_problems(self) -> list[str]:
        """Arms that will ignore our commands. The teach button on the arm puts
        it in drag-teach mode (ctrl_mode 0x2): every command is then dropped
        without an error, so a live run moves nothing (2026-11-03: four runs)."""
        out = []
        for side, arm in self.arms.items():
            mode = arm.GetArmStatus().arm_status.ctrl_mode
            if getattr(mode, "value", mode) == 0x2:
                out.append(f"{side} arm is in drag-teach mode and ignores commands: "
                           f"press the teach button on the arm once, firmly")
        return out

    def check_motors(self, max_c: float = MAX_MOTOR_C, log=print) -> None:
        """Raise MotorsTooHot if a motor or driver is over max_c, or has a fault
        other than a cooled-down overheat. That one stays latched (the driver
        then refuses to enable) after the motor cools, so it is cleared here."""
        problems = []
        for m in self.motor_health():
            hot = max(m["motor_c"], m["driver_c"])
            name = f"{m['side']} J{m['joint']}"
            if hot > max_c:
                problems.append(f"{name} at {hot} C (limit {max_c:.0f})")
            elif m["faults"] and set(m["faults"]) <= COOLED_FAULTS:
                log(f"{name}: clearing a latched overheat fault (now {hot} C)")
                self.arms[m["side"]].JointConfig(joint_num=m["joint"], set_zero=0,
                                                 acc_param_is_effective=0, max_joint_acc=0,
                                                 clear_err=0xAE)
            elif m["faults"]:
                problems.append(f"{name}: {', '.join(m['faults'])}")
        if problems:
            raise MotorsTooHot("; ".join(problems))

    def wait_fresh_state(self, max_age_s: float = 0.05, timeout_s: float = 3.0,
                         sleep=time.sleep) -> None:
        """Block until every arm's joint feedback is current (normally 200 Hz).

        A leader arm sends no joint feedback while it leads (firmware S-V1.9-1), so
        right after teleop the SDK still holds its pose from before the episode. A
        move planned from that pose is wrong by however far the operator moved it, and
        the safety filter aborted every return to the hover once real feedback came
        back mid-move (2026-11-24: "hover failed ... joint 1 to jump -1.2")."""
        deadline = time.monotonic() + timeout_s
        for side, arm in self.arms.items():
            while True:
                stamp = getattr(arm.GetArmJointMsgs(), "time_stamp", None)
                if not stamp or time.time() - stamp < max_age_s:  # no stamp: fakes, old SDKs
                    break
                if time.monotonic() > deadline:
                    raise RuntimeError(f"{side} arm: no joint feedback for "
                                       f"{time.time() - stamp:.1f} s (still leading? CAN down?)")
                sleep(0.01)

    def _read_arm(self, arm) -> list[float]:
        js = arm.GetArmJointMsgs().joint_state
        joints = [getattr(js, f"joint_{i}") / MDEG_PER_RAD for i in range(1, 7)]
        grip = arm.GetArmGripperMsgs().gripper_state.grippers_angle / UM_PER_M
        return joints + [grip]

    def get_joint_state(self) -> np.ndarray:
        return np.asarray([v for arm in self.arms.values() for v in self._read_arm(arm)],
                          dtype=np.float64)

    def get_images(self) -> dict[str, np.ndarray]:
        return self.cameras.read()

    def get_end_pose(self) -> np.ndarray:
        """(6 * n_arms,) [x, y, z m, roll, pitch, yaw rad] per arm, from the
        firmware's forward kinematics (piper_sdk: 0.001 mm, 0.001 deg)."""
        out = []
        for arm in self.arms.values():
            e = arm.GetArmEndPoseMsgs().end_pose
            out += [e.X_axis / 1e6, e.Y_axis / 1e6, e.Z_axis / 1e6,
                    *np.radians([e.RX_axis / 1e3, e.RY_axis / 1e3, e.RZ_axis / 1e3])]
        return np.asarray(out, dtype=np.float64)

    def _send_arm(self, arm, q7) -> None:
        mdeg = [int(round(v * MDEG_PER_RAD)) for v in q7[:6]]
        arm.MotionCtrl_2(0x01, 0x01, int(self.cfg.arm_speed_percent), 0x00)
        arm.JointCtrl(*mdeg)
        arm.GripperCtrl(abs(int(round(q7[6] * UM_PER_M))), self.cfg.gripper_effort, 0x01, 0)

    def command_joints(self, q: np.ndarray) -> None:
        if self.passive:
            raise RuntimeError("PiperBackend is passive (recording); refusing to command")
        q = np.asarray(q, dtype=np.float64)
        for k, arm in enumerate(self.arms.values()):
            self._send_arm(arm, q[PER_ARM * k:PER_ARM * (k + 1)])

    def hold(self) -> None:
        # Re-command the measured pose; the arms stay enabled and stiff.
        if self.passive:
            return
        for arm in self.arms.values():
            try:
                self._send_arm(arm, self._read_arm(arm))
            except Exception:  # never let hold() raise during cleanup
                pass

    def home_pose(self, j2_to_j6: np.ndarray = PARK_J2_TO_J6) -> np.ndarray:
        """Folded rest pose: J2-J6 at PARK_J2_TO_J6, base at cfg.home_base
        (or where it is), gripper closed (policies expect to start closed:
        the banana checkpoint started from an open gripper curled up)."""
        q = self.get_joint_state()
        target = q.copy()
        pose = np.array(j2_to_j6, dtype=np.float64)
        if j2_to_j6 is PARK_J2_TO_J6 and self.cfg.park_j5 is not None:
            pose[3] = self.cfg.park_j5
        for k in range(len(self.arms)):
            target[PER_ARM * k + 1:PER_ARM * k + 6] = pose
            target[PER_ARM * k + 6] = 0.0
            if self.cfg.home_base is not None:
                target[PER_ARM * k] = self.cfg.home_base[k]
        return np.clip(target, self.cfg.joint_lower, self.cfg.joint_upper)

    def home(self, hz: float = 25.0, vel: float = 0.2, sleep=time.sleep, log=print,
             j2_to_j6: np.ndarray = PARK_J2_TO_J6, order: str = "fold") -> None:
        """Fold (base kept), then turn the base to cfg.home_base. Folding
        first keeps an extended arm from sweeping across the table. Leaves
        the motors on, holding.

        The fold is staged so the gripper only turns while the arm is high:
        coming down (J2 above the target), the wrist (J4-J6, gripper) moves
        first, then J2/J3; rising from the fold, J2/J3 lift first, then the
        wrist. A wrist turning next to the base pushed the leader's handle
        into it (2026-11-19).

        order="proximal" instead moves one joint at a time from the shoulder out: J2,
        then J3, then the wrist and gripper, then the base. After a policy run the arm can
        be reaching low over the table, and turning the wrist first there can drive the
        gripper into it (2026-11-24); swinging the shoulder back first lifts it clear."""
        if self.passive:
            raise RuntimeError("PiperBackend is passive; refusing to move")
        if order not in ("fold", "proximal"):
            raise ValueError(f"order: fold or proximal, not {order!r}")
        self.wait_fresh_state()  # plan from where the arm is, not a stale reading
        safety = SafetyFilter(self.cfg)
        target = self.home_pose(j2_to_j6)
        folded = target.copy()
        q = self.get_joint_state()
        if order == "proximal":
            for k in range(len(self.arms)):
                folded[PER_ARM * k] = q[PER_ARM * k]
            stage = q.copy()
            for joints, name in ((slice(1, 2), "J2"), (slice(2, 3), "J3"), (slice(3, 7), "wrist")):
                for k in range(len(self.arms)):
                    i = PER_ARM * k
                    stage[i + joints.start:i + joints.stop] = folded[i + joints.start:i + joints.stop]
                log(f"{name} to deg {np.degrees(stage[:6]).round(0)}")
                ease_to(self, safety, stage.copy(), hz, vel=vel, sleep=sleep)
            if np.max(np.abs(target - folded)) > np.radians(0.5):
                log(f"turning base to deg {np.degrees(target[:6]).round(0)}")
                ease_to(self, safety, target, hz, vel=vel, sleep=sleep)
            return
        stage = folded.copy()
        for k in range(len(self.arms)):
            i = PER_ARM * k
            folded[i] = stage[i] = q[i]
            if q[i + 1] > folded[i + 1]:  # coming down: wrist first, J2/J3 held
                stage[i + 1:i + 3] = q[i + 1:i + 3]
            else:  # rising: J2/J3 first, wrist held
                stage[i + 3:i + 7] = q[i + 3:i + 7]
        log(f"folding to deg {np.degrees(folded[:6]).round(0)}")
        ease_to(self, safety, stage, hz, vel=vel, sleep=sleep)
        ease_to(self, safety, folded, hz, vel=vel, sleep=sleep)
        if np.max(np.abs(target - folded)) > np.radians(0.5):
            log(f"turning base to deg {np.degrees(target[:6]).round(0)}")
            ease_to(self, safety, target, hz, vel=vel, sleep=sleep)

    def hover(self, log=print, order: str = "proximal", **kw) -> None:
        """home() to HOVER_J2_TO_J6, above the fold; motors stay on. Shoulder first by
        default (the return from a task); teleop's leader arm uses order="fold"."""
        self.home(log=log, j2_to_j6=HOVER_J2_TO_J6, order=order, **kw)

    def max_motor_c(self) -> float:
        """Hottest motor or driver, deg C."""
        return float(max(max(m["motor_c"], m["driver_c"]) for m in self.motor_health()))

    def park(self, hz: float = 25.0, settle_s: float = 3.0, sleep=time.sleep, log=print) -> None:
        """home(), then power down gently instead of dropping.

        Disabling the motors at the fold drops each arm ~1 inch onto its base
        and the wrist to ~37 deg. So after home(): trigger the firmware's
        damped emergency stop (EmergencyStop 0x01: joints sink slowly), wait settle_s,
        disable, then clear the e-stop (0x02) so the next EnablePiper works.
        """
        self.home(hz=hz, sleep=sleep, log=log)
        log("damped stop, then disable")
        for arm in self.arms.values():
            arm.EmergencyStop(0x01)
        sleep(settle_s)
        for arm in self.arms.values():
            arm.DisablePiper()
            arm.EmergencyStop(0x02)

    def close(self) -> None:
        if self.cameras:
            self.cameras.close()


class PiperLeader:
    """A Piper in teaching mode (MasterSlaveConfig 0xFA): limp, moved by hand,
    broadcasting its joint targets on the bus."""

    def __init__(self, can: str, sdk_factory=None):
        self.arm = (sdk_factory or piper_sdk_interface)(can)

    def connect(self) -> None:
        self.arm.ConnectPort()
        self.teach()

    def teach(self) -> None:
        """Into teaching mode (limp, broadcasting); restore_follower_mode() undoes it."""
        self.arm.MasterSlaveConfig(0xFA, 0, 0, 0)  # teaching input arm
        time.sleep(0.3)

    def wait_for_broadcast(self, timeout_s: float = 30.0, settle_s: float = 0.2,
                           tol_rad: float = 0.02, sleep=time.sleep) -> None:
        """Block until the leader's broadcast is complete and steady.

        A teaching arm broadcasts only while it is being moved, and its six
        joints arrive in three CAN frames (0x155-0x157): until each has been
        seen the SDK reports 0 for those joints. So wait for the first frame,
        then for readings that stay within tol_rad for settle_s.
        """
        deadline = time.monotonic() + timeout_s
        ts0 = self.arm.GetArmJointCtrl().time_stamp
        while self.arm.GetArmJointCtrl().time_stamp == ts0:
            if time.monotonic() > deadline:
                raise RuntimeError("leader sent nothing: move it a little by hand "
                                   "(is it in teaching mode and powered?)")
            sleep(0.02)
        ref, steady_since = self.read(), time.monotonic()
        while time.monotonic() - steady_since < settle_s:
            if time.monotonic() > deadline:
                raise RuntimeError("leader readings never settled; hold it still for a moment")
            sleep(0.02)
            q = self.read()
            if np.max(np.abs(q[:6] - ref[:6])) > tol_rad:
                ref, steady_since = q, time.monotonic()

    def restore_follower_mode(self) -> None:
        self.arm.MasterSlaveConfig(0xFC, 0, 0, 0)

    def read(self) -> np.ndarray:
        """(7,) joint targets the leader broadcasts: 6 joints rad + gripper m."""
        j = self.arm.GetArmJointCtrl().joint_ctrl
        g = self.arm.GetArmGripperCtrl().gripper_ctrl
        return np.asarray([getattr(j, f"joint_{i}") / MDEG_PER_RAD for i in range(1, 7)]
                          + [abs(g.grippers_angle) / UM_PER_M], dtype=np.float64)

    def read_feedback(self) -> np.ndarray:
        """(7,) measured joints (rad) + gripper (m), for comparison."""
        j = self.arm.GetArmJointMsgs().joint_state
        g = self.arm.GetArmGripperMsgs().gripper_state
        return np.asarray([getattr(j, f"joint_{i}") / MDEG_PER_RAD for i in range(1, 7)]
                          + [g.grippers_angle / UM_PER_M], dtype=np.float64)
