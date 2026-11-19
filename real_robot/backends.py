"""Hardware backends. All values here are in REAL robot units."""
from __future__ import annotations

import abc

import numpy as np

from .config import PER_ARM, SIM_IMAGE_HW, RobotConfig


class RobotBackend(abc.ABC):
    """Minimal interface the runner needs. Implement one per robot."""

    @abc.abstractmethod
    def connect(self) -> None: ...

    @abc.abstractmethod
    def get_joint_state(self) -> np.ndarray:
        """(7 * n_arms,) [arm 6, grip] per arm in cfg.arms order, real units."""

    @abc.abstractmethod
    def get_images(self) -> dict[str, np.ndarray]:
        """cfg.camera_names -> HxWx3 uint8 RGB."""

    @abc.abstractmethod
    def command_joints(self, q: np.ndarray) -> None:
        """Send one position target (already safety-filtered)."""

    @abc.abstractmethod
    def hold(self) -> None:
        """Freeze at the current position. Must be safe to call any time."""

    def close(self) -> None:
        pass


class MockBackend(RobotBackend):
    """Software robot: tracks commands with first-order lag, random images."""

    def __init__(self, cfg: RobotConfig, seed: int = 0, lag: float = 0.5):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.lag = lag
        self.q = np.zeros(cfg.state_dim)
        self.commands: list[np.ndarray] = []
        self.held = 0

    def connect(self) -> None:
        pass

    def get_joint_state(self) -> np.ndarray:
        return self.q.copy()

    def get_images(self) -> dict[str, np.ndarray]:
        return {c: self.rng.integers(0, 256, (*SIM_IMAGE_HW, 3), dtype=np.uint8)
                for c in self.cfg.camera_names}

    def command_joints(self, q: np.ndarray) -> None:
        q = np.asarray(q, dtype=np.float64)
        self.commands.append(q.copy())
        self.q = self.q + self.lag * (q - self.q)

    def hold(self) -> None:
        self.held += 1


class OpenCVCameras:
    """Reads the three policy cameras via OpenCV; resizes to sim resolution."""

    def __init__(self, devices: dict[str, str | int], names):
        missing = [c for c in names if c not in devices]
        if missing:
            raise ValueError(f"config.cameras missing {missing}")
        import cv2  # lazy: only the hardware box needs it

        self.cv2 = cv2
        self.caps = {}
        for name in names:
            cap = cv2.VideoCapture(devices[name])
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, SIM_IMAGE_HW[1])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, SIM_IMAGE_HW[0])
            if not cap.isOpened():
                raise RuntimeError(f"cannot open camera {name} ({devices[name]!r})")
            self.caps[name] = cap

    def read(self) -> dict[str, np.ndarray]:
        out = {}
        for name, cap in self.caps.items():
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError(f"camera {name} read failed")
            if bgr.shape[:2] != SIM_IMAGE_HW:
                bgr = self.cv2.resize(bgr, (SIM_IMAGE_HW[1], SIM_IMAGE_HW[0]))
            out[name] = self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB)
        return out

    def close(self) -> None:
        for cap in self.caps.values():
            cap.release()


class ArxX5Backend(RobotBackend):
    """Two ARX X5 arms. SDK calls are left unimplemented on purpose.

    Fill the four TODOs from the ARX SDK installed on the robot PC (versions
    differ; do not guess the API). Everything else in the pipeline is tested.
    """

    def __init__(self, cfg: RobotConfig):
        self.cfg = cfg
        self.cameras: OpenCVCameras | None = None
        self.left = self.right = None

    def connect(self) -> None:
        # TODO(sdk): open both arms (e.g. CAN interfaces for left/right),
        # enable motors in position mode, store handles in self.left/right,
        # then: self.cameras = OpenCVCameras(self.cfg.cameras, self.cfg.camera_names)
        raise NotImplementedError("ArxX5Backend.connect: wire up the ARX SDK")

    def get_joint_state(self) -> np.ndarray:
        # TODO(sdk): read 6 joint positions + gripper per arm, return 14-D.
        raise NotImplementedError

    def get_images(self) -> dict[str, np.ndarray]:
        assert self.cameras is not None
        return self.cameras.read()

    def command_joints(self, q: np.ndarray) -> None:
        # TODO(sdk): send q[0:6], q[6] to left; q[7:13], q[13] to right.
        raise NotImplementedError

    def hold(self) -> None:
        # TODO(sdk): command current position (or SDK hold/damping mode).
        raise NotImplementedError

    def close(self) -> None:
        if self.cameras:
            self.cameras.close()


_MDEG_PER_RAD = 1000.0 * 180.0 / np.pi  # piper_sdk joints are 0.001 deg
_UM_PER_M = 1e6  # piper_sdk gripper stroke is 0.001 mm


def _default_piper_factory(can_name: str):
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
        self.sdk_factory = sdk_factory or _default_piper_factory
        self.cameras = cameras
        self.arms: dict = {}

    def connect(self, enable_timeout_s: float = 5.0) -> None:
        import time

        for side, can in self.cfg.arms.items():
            arm = self.sdk_factory(can)
            arm.ConnectPort()
            self.arms[side] = arm
            if self.passive:
                continue
            deadline = time.monotonic() + enable_timeout_s
            while not arm.EnablePiper():
                if time.monotonic() > deadline:
                    raise RuntimeError(f"{side} Piper did not enable on "
                                       f"{can}")
                time.sleep(0.01)
        if self.cameras is None:
            self.cameras = OpenCVCameras(self.cfg.cameras, self.cfg.camera_names)

    def _read_arm(self, arm) -> list[float]:
        js = arm.GetArmJointMsgs().joint_state
        joints = [getattr(js, f"joint_{i}") / _MDEG_PER_RAD for i in range(1, 7)]
        grip = arm.GetArmGripperMsgs().gripper_state.grippers_angle / _UM_PER_M
        return joints + [grip]

    def get_joint_state(self) -> np.ndarray:
        return np.asarray([v for arm in self.arms.values() for v in self._read_arm(arm)],
                          dtype=np.float64)

    def get_images(self) -> dict[str, np.ndarray]:
        return self.cameras.read()

    def _send_arm(self, arm, q7) -> None:
        mdeg = [int(round(v * _MDEG_PER_RAD)) for v in q7[:6]]
        arm.MotionCtrl_2(0x01, 0x01, int(self.cfg.arm_speed_percent), 0x00)
        arm.JointCtrl(*mdeg)
        arm.GripperCtrl(abs(int(round(q7[6] * _UM_PER_M))), 1000, 0x01, 0)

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

    def close(self) -> None:
        if self.cameras:
            self.cameras.close()


def make_backend(name: str, cfg: RobotConfig) -> RobotBackend:
    if name == "mock":
        return MockBackend(cfg)
    if name == "arx_x5":
        return ArxX5Backend(cfg)
    if name == "piper":
        return PiperBackend(cfg)
    raise ValueError(f"unknown backend {name!r}")
