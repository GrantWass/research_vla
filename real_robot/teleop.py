"""Leader/follower teleop between two Pipers on separate CAN adapters.

The leader is put in teaching mode (MasterSlaveConfig 0xFA): it can be moved by
hand and broadcasts its joint targets. Each control step the follower is sent
those targets through SafetyFilter (limits + per-step rate), so a fast hand
motion makes the follower lag instead of jump. Startup first eases the follower
onto the leader's pose.

  python3 -m real_robot.teleop --leader can_piper2 \\
      --follower-config real_robot/configs/piper_1.json --seconds 120

With --record DIR it also records demos into a new LeRobot dataset (run it
with the LeRobot venv, in your own terminal; see real_robot/recorder.py).
Between episodes both arms hold a hover pose ~5 cm above the fold (motors
on; they park to cool if a motor passes 55 C). Space checks the motors
(temperature, faults) and moves both to the hover; hold the leader's handle
(it goes limp), wiggle it, hold it still, and recording starts once the
follower follows. Enter saves the episode, r discards it, q ends the
session (both park). --park-between parks them between episodes instead
(keyed_session):

  ~/lerobot_robot_piper/.venv/bin/python -m real_robot.teleop --record demos/pick_cube \\
      --task "put the cube in the cup"

The leader is switched back to normal mode (0xFC) when the session ends;
--restore-leader does only that.
"""
from __future__ import annotations

import argparse
import signal
import threading
import time

import numpy as np

from .backends import ease_to
from .cameras import NoCameras
from .config import load_config
from .piper import PiperBackend, PiperLeader
from .recorder import KEY_HELP
from .safety import SafetyFilter

START_MISMATCH_RAD = 0.8  # refuse to start if follower and leader differ more (~46 deg; eased at 0.3 rad/s)
LEADER_GLITCH_RAD = 0.5  # leader joint jump between two samples that we treat as bad data
FOLLOW_LAG_ABORT = 1.0   # follower this far behind the leader on any joint: stop (stuck/blocked)


def teleop(leader: PiperLeader, robot: PiperBackend, cfg, seconds: float, hz: float,
           on_step=None, sleep=time.sleep, log=print, wait_s: float = 120.0) -> dict:
    """Follow the leader for `seconds`. on_step(state, cmd, lead) runs after each
    command; returning True ends the session early (status "ok")."""
    safety = SafetyFilter(cfg)
    log("waiting for the leader: move it a little by hand, then hold it still")
    leader.wait_for_broadcast(timeout_s=wait_s, sleep=sleep)
    lead = np.clip(leader.read(), cfg.joint_lower, cfg.joint_upper)
    gap = np.abs(lead[:6] - robot.get_joint_state()[:6])
    if np.max(gap) > START_MISMATCH_RAD:
        robot.hold()
        raise RuntimeError(f"leader and follower differ by {np.degrees(gap).round(0)} deg; "
                           f"bring them closer (e.g. both folded at rest) before starting")
    log(f"leader at deg {np.degrees(lead[:6]).round(1)}, grip {lead[6] * 1000:.1f} mm; "
        f"easing follower onto it")
    ease_to(robot, safety, lead, hz, sleep=sleep)
    log("FOLLOWING: move the leader arm now")
    status, steps, prev, t0 = "ok", 0, lead, time.monotonic()
    try:
        while time.monotonic() - t0 < seconds:
            tick = time.monotonic()
            lead = leader.read()
            if not np.all(np.isfinite(lead)) or np.max(np.abs(lead[:6] - prev[:6])) > LEADER_GLITCH_RAD:
                raise RuntimeError(f"leader reading jumped: {np.degrees(lead[:6]).round(1)}")
            prev = lead
            cur = robot.get_joint_state()
            target = np.clip(lead, cfg.joint_lower, cfg.joint_upper)
            gaps = np.abs(target[:6] - cur[:6])
            lag = float(np.max(gaps))
            if lag > FOLLOW_LAG_ABORT:
                raise RuntimeError(f"follower joint {int(np.argmax(gaps)) + 1} is {lag:.2f} rad "
                                   f"behind the leader")
            cmd = cur + np.clip(target - cur, -safety.max_delta, safety.max_delta)
            robot.command_joints(cmd)
            steps += 1
            if on_step is not None and on_step(cur, cmd, lead):
                break
            if steps % int(hz * 5) == 0:
                log(f"t={time.monotonic() - t0:5.1f}s leader deg {np.degrees(lead[:6]).round(0)} "
                    f"grip {lead[6] * 1000:.0f} mm (follower {cur[6] * 1000:.0f}) lag {np.degrees(lag):.1f} deg")
            sleep(max(0.0, 1.0 / hz - (time.monotonic() - tick)))
    except KeyboardInterrupt:
        status = "interrupted"
    except Exception as e:  # noqa: BLE001  any failure: stop and hold
        status = f"stopped: {e}"
    finally:
        robot.hold()
    return {"status": status, "steps": steps}


def wait_key(keys, wanted: str, sleep=time.sleep) -> str:
    while True:
        k = keys.get()
        if k is not None and k in wanted:
            return k
        sleep(0.05)


def at_once(*moves) -> None:
    """Run arm moves side by side, one thread each (every arm has its own CAN bus), so
    both arms home / hover / park together instead of one after the other (2026-11-24).
    Waits for all of them, even on Ctrl-C (a half-run move must not race the cleanup's
    park), then re-raises the first error."""
    errors = []

    def run(move):
        try:
            move()
        except BaseException as e:  # noqa: BLE001  reported below, in the caller's thread
            errors.append(e)

    threads = [threading.Thread(target=run, args=(m,), daemon=True) for m in moves]
    for t in threads:
        t.start()
    interrupted = False
    for t in threads:
        while t.is_alive():
            try:
                t.join()
            except KeyboardInterrupt:
                interrupted = True
    if interrupted:
        raise KeyboardInterrupt
    if errors:
        raise errors[0]


def park_both(robot, leader_arm, log=print) -> None:
    """park_if_on for both arms at once."""
    at_once(lambda: park_if_on(robot, "close arm", log), lambda: park_if_on(leader_arm, "far arm", log))


class TeeLog:
    """sys.stdout that also appends every line, time-stamped, to a file: the session's
    messages survive the terminal, so a stuck arm can be looked into afterwards (2026-11-24)."""

    def __init__(self, stream, path: str):
        self.stream, self.file, self.at_line_start = stream, open(path, "a", buffering=1), True

    def write(self, text: str) -> int:
        self.stream.write(text)
        for part in text.splitlines(keepends=True):
            if self.at_line_start and part.strip():
                self.file.write(time.strftime("%H:%M:%S "))
            self.file.write(part)
            self.at_line_start = part.endswith("\n")
        return len(text)

    def flush(self) -> None:
        self.stream.flush()
        self.file.flush()

    def isatty(self) -> bool:
        return self.stream.isatty()

    def fileno(self) -> int:
        return self.stream.fileno()


def arm_report(arm, name: str) -> str:
    """One line on an arm's state for the session log: joints, control mode, status,
    motors, faults. Never raises (it runs while cleaning up)."""
    try:
        q = np.degrees(arm.get_joint_state()[:6]).round(1)
        st = arm.arms[next(iter(arm.arms))].GetArmStatus().arm_status
        val = lambda v: getattr(v, "value", v)  # noqa: E731
        faults = [f"J{m['joint']} {','.join(m['faults'])}" for m in arm.motor_health() if m["faults"]]
        return (f"{name}: joints {q}, ctrl_mode 0x{val(st.ctrl_mode):x}, status 0x{val(st.arm_status):x}, "
                f"err 0x{val(st.err_code):x}, motors {'on' if arm.motors_on() else 'OFF'}, "
                f"hottest {arm.max_motor_c():.0f} C, faults {faults or 'none'}"
                + "".join(f"; {p}" for p in arm.control_problems()))
    except Exception as e:  # noqa: BLE001
        return f"{name}: state unreadable ({e!r})"


def park_if_on(arm, name: str, log=print) -> None:
    """Fold, damped stop, motors off; skipped if the motors are already off (then warn
    if the arm was left out of the fold: the session's end found the close arm off,
    reaching over the table, 2026-11-24)."""
    try:
        if not arm.motors_on():
            q = arm.get_joint_state()
            if np.max(np.abs(np.degrees(q[1:3]))) > 15:
                log(f"WARNING: the {name} has its motors off away from the fold (deg "
                    f"{np.degrees(q[:6]).round(0)}): not moving it. When clear: "
                    f"python -m real_robot.arm hover --arms N --yes, then make park")
        if arm.motors_on():
            log(f"parking the {name} (motors off)")
            arm.park(log=lambda *a: None)
    except Exception as e:  # noqa: BLE001  report; the arm holds or rests where it is
        log(f"parking the {name} failed ({e}); run `make park`")


# --start-holding: how wide the close arm's gripper opens for the operator to put the
# object between its jaws, and how long the close takes before recording starts.
HAND_OPEN_M = 0.08
HAND_CLOSE_S = 1.5


def hand_object(robot, keys, log=print, sleep=time.sleep) -> bool:
    """--start-holding, before an episode: open the close arm's gripper at the hover,
    the operator puts the object between its jaws by hand, Space closes it (q cancels).
    The demo then starts holding the object, which the place skills never show
    (the voice agent's retries start that way, 2026-11-24). True if it closed."""
    q = robot.get_joint_state().copy()
    q[6] = HAND_OPEN_M
    robot.command_joints(q)
    log("PUT THE OBJECT between the close arm's jaws, hold it there, then Space "
        "(q: no episode)")
    if wait_key(keys, " qQ") in "qQ":
        q[6] = 0.0
        robot.command_joints(q)
        return False
    q[6] = 0.0
    robot.command_joints(q)
    sleep(HAND_CLOSE_S)
    width = robot.get_joint_state()[6] * 1000
    log(f"gripper closed at {width:.0f} mm"
        + ("  (nothing in the jaws? r discards the episode)" if width < 10 else ""))
    return True


# Hover mode: hottest motor/driver at which both arms park to cool instead of
# holding the hover (sessions refuse to start above MAX_MOTOR_C, 60).
HOVER_COOL_C = 55.0


def hover_or_park(robot, leader_arm, log=print) -> bool:
    """Between episodes in hover mode: both arms powered at the hover pose, or
    parked (motors off) if a motor is over HOVER_COOL_C or the move fails.
    Returns True if they hover."""
    try:
        hot = max(robot.max_motor_c(), leader_arm.max_motor_c())
        if hot > HOVER_COOL_C:
            log(f"a motor is at {hot:.0f} C (over {HOVER_COOL_C:.0f}): parking both to cool; "
                f"`make status` shows the temperatures, Space hovers again")
        else:
            def up(arm, order):
                if not arm.motors_on():
                    arm.enable()
                arm.hover(log=lambda *a: None, order=order)
            # the leader keeps the wrist-first fold staging (its handle vs the base, 2026-11-19)
            at_once(lambda: up(leader_arm, "fold"), lambda: up(robot, "proximal"))
            return True
    except Exception as e:  # noqa: BLE001  report, then park: never leave them half-moved
        log(f"hover failed ({e}); parking both")
    park_both(robot, leader_arm, log)
    return False


def keyed_session(robot, leader_arm, leader, cfg, recorder, keys, hz: float,
                  wait_s: float = 120.0, log=print, hover: bool = False,
                  start_holding: bool = False) -> None:
    """Record episodes with both arms parked, motors off, between them.

    Space: motor check (temperature, faults), power up, home both, far arm
    into teaching mode, follow and record (recorder.begin). The episode
    ends on Enter / r / q (or an error); then the far arm leaves teaching
    mode and both park while the episode saves in the background. Idle
    arms holding the fold heated the close arm's J5 to 67 C (2026-10-15).

    hover=True: episodes start and end at the hover pose (~5 cm above the
    fold) and both arms hold it, motors on, between episodes, so the
    leader's handle stays clear of its base and easy to grab. They park
    to cool when a motor passes HOVER_COOL_C (hover_or_park).

    start_holding=True: after the hover, hand_object() opens the close arm's
    gripper for the operator to put the object in, and closes it on Space, so
    every episode starts holding something. With a plan (recorder.plan, teleop
    --plan), each episode's prompt and layout note are shown before its Space,
    and only items marked hold start holding.
    """
    from .piper import MotorsTooHot

    def settle() -> bool:  # between episodes: True if the arms hover
        if hover:
            return hover_or_park(robot, leader_arm, log)
        park_both(robot, leader_arm, log)
        return False

    hovering = settle()
    while not recorder.done():
        item = recorder.next_item() if hasattr(recorder, "next_item") else None
        holding = start_holding or bool(item and item.hold)
        if item is not None:
            n = len(recorder.plan)
            log(f"\n=== NEXT {recorder.queued + 1}/{n}: '{item.task}'"
                + ("  [STARTS HOLDING: Space opens the gripper]" if item.hold else ""))
            if item.note:
                log(f"    set up: {item.note}")
        if hovering:
            log(f"\nREADY: arms hovering. Hold the far arm's handle (it goes limp on Space). {KEY_HELP}")
        else:
            log(f"\nREADY: arms parked. {KEY_HELP}")
        if wait_key(keys, " qQ") in "qQ":
            break
        stuck = leader_arm.control_problems() + robot.control_problems()
        if stuck:
            log("NOT STARTING: " + "; ".join(stuck) + ". Then Space")
            continue
        try:
            robot.check_motors(log=log)
            leader_arm.check_motors(log=log)
        except MotorsTooHot as e:
            log(f"NOT STARTING, motors need to cool: {e}. Check `make status`; Space to try again")
            if hovering:
                park_both(robot, leader_arm, log)
                hovering = False
            continue
        try:
            log("powering up and homing both arms")
            robot.enable()
            leader_arm.enable()
            if hover:
                at_once(lambda: leader_arm.hover(log=lambda *a: None, order="fold"),
                        lambda: robot.hover(log=lambda *a: None))
            else:
                at_once(lambda: leader_arm.home(log=lambda *a: None),
                        lambda: robot.home(log=lambda *a: None))
            if holding and not hand_object(robot, keys, log):
                log("no episode: the gripper was not loaded")
                continue
            leader.teach()
            recorder.wait_for_save()
            recorder.begin()
            summary = teleop(leader, robot, cfg, float("inf"), hz, on_step=recorder,
                             wait_s=wait_s, log=log)
            if summary["status"] not in ("ok",):
                recorder.abandon(summary["status"])
                log(f"teleop {summary['status']}")
                if summary["status"] == "interrupted":
                    raise KeyboardInterrupt
        except RuntimeError as e:  # leader never moved, start gap, enable failed
            recorder.abandon(str(e))
            if recorder.save_error is not None:
                raise  # a lost episode ends the session
            log(f"episode not recorded: {e}")
        finally:
            leader.restore_follower_mode()
            try:
                leader_arm.enable()  # after teaching mode: hold, so park can fold it
            except RuntimeError as e:
                log(f"far arm: {e}")
            hovering = settle()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leader", default="can_piper2", help="leader CAN interface")
    ap.add_argument("--follower-config", default="real_robot/configs/piper_1.json")
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--hz", type=float, default=50.0)
    ap.add_argument("--speed-percent", type=int, default=60,
                    help="follower firmware speed cap for teleop (configs use 30 for policies; "
                         "at 30 a hand-guided leader outruns the follower)")
    ap.add_argument("--restore-leader", action="store_true",
                    help="only switch the leader arm back to follower mode, then exit")
    rec = ap.add_argument_group("demo recording (LeRobot venv)")
    rec.add_argument("--record", metavar="DIR", help="new LeRobot dataset directory")
    rec.add_argument("--task", help="instruction stored with every frame")
    rec.add_argument("--episodes", type=int, default=0,
                     help="end the session after this many saved episodes (0: until q)")
    rec.add_argument("--episode-seconds", type=float, default=None,
                     help="fixed-length episodes instead of the keys (Space/Enter/r/q)")
    rec.add_argument("--reset-seconds", type=float, default=10.0,
                     help="with --episode-seconds: pause between episodes to reset the scene")
    rec.add_argument("--max-episode-seconds", type=float, default=180.0,
                     help="with the keys: discard an episode this long (missed Enter)")
    rec.add_argument("--fps", type=int, default=30)
    rec.add_argument("--leader-config", default="real_robot/configs/piper_2.json",
                     help="leader arm config, for homing it")
    rec.add_argument("--park-between", action="store_true",
                     help="park both arms (motors off) between episodes and start each from the "
                          "fold, instead of holding the hover pose (keyed_session)")
    rec.add_argument("--plan", metavar="FILE",
                     help="one episode per line, 'instruction|hold|note' (recorder.load_plan): "
                          "a session of different prompts in order; replaces --task/--episodes")
    rec.add_argument("--plan-skip", type=int, default=0,
                     help="with --plan: skip the first N lines (already recorded)")
    rec.add_argument("--start-holding", action="store_true",
                     help="before each episode open the close arm's gripper, put the object "
                          "in by hand, Space closes it: demos that start holding something")
    rec.add_argument("--no-home", action="store_true",
                     help="don't move both arms home before and after the session")
    args = ap.parse_args(argv)
    if args.record and not (args.task or args.plan):
        ap.error("--record needs --task or --plan")
    plan = None
    if args.plan:
        if args.episode_seconds is not None:
            ap.error("--plan works with the keys, not --episode-seconds")
        from .recorder import load_plan

        plan = load_plan(args.plan)[args.plan_skip:]
        if not plan:
            ap.error(f"--plan-skip {args.plan_skip}: nothing left in {args.plan}")
    args.plan_items = plan

    # A SIGTERM (e.g. from `timeout` or kill) or SIGHUP (terminal closed) must still run
    # the cleanup below: hold the follower and take the leader out of teaching mode.
    def _stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGHUP, _stop)

    leader = PiperLeader(args.leader)
    if args.restore_leader:
        leader.arm.ConnectPort()
        leader.restore_follower_mode()
        print(f"{args.leader}: MasterSlaveConfig -> follower (0xFC)")
        return 0
    cfg = load_config(args.follower_config)
    cfg.arm_speed_percent = args.speed_percent
    recorder = keys = leader_arm = None
    home = bool(args.record) and not args.no_home
    if args.record:
        from .recorder import DemoRecorder, create_dataset

        dataset = create_dataset(args.record, cfg, args.fps)
        if args.episode_seconds is None:
            from .keys import KeyReader

            keys = KeyReader()  # fails early without a terminal
    if keys is not None:
        return keyed_main(args, cfg, leader, dataset, keys)
    robot = PiperBackend(cfg, cameras=None if args.record else NoCameras())
    robot.connect()
    if home:  # both arms start folded, facing the table: the start check passes
        print("moving both arms home")
        leader_arm = PiperBackend(load_config(args.leader_config), cameras=NoCameras())
        leader_arm.connect()
        at_once(leader_arm.home, robot.home)
    leader.connect()
    if args.record:
        recorder = DemoRecorder(dataset, robot, cfg, args.task, fps=args.fps,
                                episodes=args.episodes or 10, episode_s=args.episode_seconds,
                                reset_s=args.reset_seconds)
    seconds = float("inf") if recorder else args.seconds
    try:
        summary = teleop(leader, robot, cfg, seconds, args.hz, on_step=recorder)
    except RuntimeError as e:  # e.g. leader never moved, or start gap too large
        summary = {"status": f"stopped: {e}", "steps": 0}
    finally:
        if recorder is not None:
            summary_saved = recorder.close()
        # Leave the leader in normal mode (in teaching mode it stays silent on
        # the bus and ignores commands). It stays where it is, motors holding.
        leader.restore_follower_mode()
        if home:
            print("moving both arms home")
            try:
                at_once(robot.home, leader_arm.home)
            except Exception as e:  # noqa: BLE001  report; the arms hold where they are
                print(f"homing failed ({e}); the arms hold where they are")
        robot.close()
    if recorder is not None:
        summary["episodes_saved"] = summary_saved
        summary["dataset"] = args.record
    print(summary)
    return 0 if summary["status"] in ("ok", "interrupted") else 2


def keyed_main(args, cfg, leader, dataset, keys) -> int:
    """make record: keyed_session, then park both arms, motors off."""
    from .recorder import KeyedRecorder

    import sys

    log_path = args.record.rstrip("/") + ".log"
    sys.stdout = TeeLog(sys.stdout, log_path)
    print(f"session log: {log_path}")
    robot = PiperBackend(cfg)
    leader_arm = PiperBackend(load_config(args.leader_config), cameras=NoCameras())
    recorder = None
    status = "ok"
    try:
        robot.connect(enable=False)
        leader_arm.connect(enable=False)
        leader.arm.ConnectPort()
        plan = getattr(args, "plan_items", None)
        recorder = KeyedRecorder(dataset, robot, cfg, args.task, fps=args.fps,
                                 key_source=keys.get, episodes=args.episodes,
                                 max_episode_s=args.max_episode_seconds, plan=plan)
        if plan:
            print(f"plan: {len(plan)} episodes from {args.plan}, dataset {args.record}")
        else:
            print(f"task '{args.task}', dataset {args.record}")
        keyed_session(robot, leader_arm, leader, cfg, recorder, keys, args.hz,
                      hover=not args.park_between, start_holding=args.start_holding)
    except KeyboardInterrupt:
        status = "interrupted"
    except Exception as e:  # noqa: BLE001  stop, park, keep what is saved
        status = f"stopped: {e}"
        print(status)
    finally:
        keys.close()  # give the terminal back
        saved = recorder.close() if recorder is not None else 0
        print("arms at the end: " + arm_report(robot, "close arm") + " | "
              + arm_report(leader_arm, "far arm"))
        leader.restore_follower_mode()
        park_both(robot, leader_arm)
        robot.close()
    print({"status": status, "episodes_saved": saved, "dataset": args.record})
    return 0 if status in ("ok", "interrupted") else 2


if __name__ == "__main__":
    raise SystemExit(main())
