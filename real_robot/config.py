"""Robot/safety config. Loaded from JSON so the Mac test suite needs no PyYAML."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

# Per arm: 6 joints then 1 gripper; arms are concatenated in `arms` order
# (a Piper robot is one arm, so the state is 7-D).
ARM_DOF = 6
PER_ARM = ARM_DOF + 1

# Camera frames are delivered at this size (the cameras' native 640x480;
# policies resize to their own input size).
IMAGE_HW = (480, 640)

_PER_JOINT = ("joint_lower", "joint_upper", "max_step_delta", "joint_sign", "joint_offset")


@dataclass
class RobotConfig:
    """One robot: one or more arms driven by one runner/recorder process."""

    # Arm name -> CAN interface (pinned by real_robot/can_persist.sh).
    # The state/action vector concatenates arms in this order, PER_ARM each.
    arms: dict[str, str] = field(default_factory=lambda: {"arm": "can_piper1"})
    # Per-joint lists, len == state_dim. None -> loose placeholder defaults;
    # fill from the vendor spec before any live run.
    joint_lower: list[float] | None = None
    joint_upper: list[float] | None = None
    # Max change in commanded position per control step (rad, or gripper units).
    # Larger requested jumps are rate-limited toward the target.
    max_step_delta: list[float] | None = None
    # A requested jump this large means the policy and robot disagree badly
    # (wrong joint order, units, sign): stop instead of rate-limiting.
    abort_delta: float = 0.6
    # True: a jump over abort_delta is logged and rate-limited (max_step_delta)
    # instead of stopping the run. For known-flaky checkpoints only.
    clamp_jumps: bool = False
    # With SafetyFilter.filter(prev_cmd=...): stop if the command runs this far
    # ahead of the measured joints (rad; not the gripper, which stays open on
    # a held object): the arm is blocked or not following. Normal lag through
    # 2 Hz smoothing at demo speed is ~0.4 rad (2026-10-28), hence 0.6.
    max_tracking_error: float = 0.6
    # Linear map between policy gripper units ("sim", the units the policy was
    # trained in) and real gripper units (m).
    gripper_sim_range: list[float] = field(default_factory=lambda: [0.0, 1.0])
    gripper_real_range: list[float] = field(default_factory=lambda: [0.0, 1.0])
    # Per-joint sign/offset if the real zero or direction differs from the
    # policy's: policy = sign * real + offset (gripper uses the range map).
    joint_sign: list[float] | None = None
    joint_offset: list[float] | None = None
    control_hz: float = 25.0
    # Camera names the policy sees, in order, and the device for each
    # (OpenCV index, /dev/v4l path, or "orbbec[:serial]"). Devices only needed on hardware.
    camera_names: list[str] = field(default_factory=lambda: ["cam_high", "cam_wrist"])
    cameras: dict[str, str | int] = field(default_factory=dict)
    # Per arm: the base (joint 1) angle, rad, that faces the work area. park()
    # and home() turn the base back to it after folding. None keeps the base.
    home_base: list[float] | None = None
    # The fold's J5 (rad) for this arm, if not PARK_J2_TO_J6's 36.8 deg: the far
    # arm's leader handle meets its base at ~21 deg, so folding to 36.8 stalls it.
    park_j5: float | None = None
    # Piper firmware-side speed cap (MotionCtrl_2 speed, percent).
    arm_speed_percent: int = 30
    # gripper force limit, piper_sdk units 0.001 N/m (0-5000): how hard a closed gripper squeezes
    gripper_effort: int = 1000
    verified: bool = False  # set true once limits/mapping are checked on hardware

    def __post_init__(self) -> None:
        n = self.state_dim
        for name, default in (("joint_lower", -3.14), ("joint_upper", 3.14),
                              ("max_step_delta", 0.05), ("joint_sign", 1.0),
                              ("joint_offset", 0.0)):
            if getattr(self, name) is None:
                setattr(self, name, [default] * n)

    @property
    def state_dim(self) -> int:
        return PER_ARM * len(self.arms)

    @property
    def gripper_idx(self) -> list[int]:
        return [PER_ARM * k + ARM_DOF for k in range(len(self.arms))]

    def validate(self) -> None:
        if not self.arms:
            raise ValueError("arms must name at least one arm")
        for name in _PER_JOINT:
            if len(getattr(self, name)) != self.state_dim:
                raise ValueError(f"{name} must have {self.state_dim} entries "
                                 f"({len(self.arms)} arm(s) x {PER_ARM})")
        if any(lo >= hi for lo, hi in zip(self.joint_lower, self.joint_upper)):
            raise ValueError("joint_lower must be < joint_upper everywhere")
        if any(d <= 0 for d in self.max_step_delta):
            raise ValueError("max_step_delta must be positive")
        for name in ("gripper_sim_range", "gripper_real_range"):
            r = getattr(self, name)
            if len(r) != 2 or r[0] == r[1]:
                raise ValueError(f"{name} must be [lo, hi] with lo != hi")
        if self.control_hz <= 0:
            raise ValueError("control_hz must be positive")
        if self.home_base is not None and len(self.home_base) != len(self.arms):
            raise ValueError(f"home_base needs one angle per arm ({len(self.arms)})")
        if not self.camera_names:
            raise ValueError("camera_names must not be empty")


def _read_json(path: str) -> dict:
    """A config file; "extends": "<file>" (relative to it) loads that file first
    and overrides its keys. Keys starting with "_" are comments."""
    with open(path) as f:
        raw = json.load(f)
    base = raw.pop("extends", None)
    if base is not None:
        raw = {**_read_json(os.path.join(os.path.dirname(path), base)), **raw}
    # This machine's devices (real_robot/configs/local.json, from `make rig-probe`), keyed by
    # file stem: {"piper_1": {"cameras": {...}}} applies to piper_1.json and every file extending it.
    from .rig import local_overrides

    stem = os.path.splitext(os.path.basename(path))[0]
    raw = {**raw, **local_overrides().get(stem, {})}
    return {k: v for k, v in raw.items() if not k.startswith("_")}


def load_config(path: str | None) -> RobotConfig:
    cfg = RobotConfig() if path is None else RobotConfig(**_read_json(path))
    cfg.validate()
    return cfg
