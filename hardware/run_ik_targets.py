"""Run the tools/visualize_ik.py target sequence on the physical SO-101.

This is the hardware counterpart of tools/visualize_ik.py. It solves the same
IK targets with the same solver, converts the joint solutions to degrees and
sends them to the physical SO-101 through the course so101_utils motor bus
(calibration_files/<name>.json).

The arm starts from its measured configuration, so the joint solutions can
differ slightly from the simulation run, which starts at q = 0. The gripper is
held at its current position.

Safety
------
* Without --execute or --home the script only prints the planned commands.
* The unreachable target U is skipped unless --include-unreachable is given.
* Support the arm before connecting: so101_utils briefly releases torque while
  it configures the motors. By default the arm keeps torque after the script
  exits; pass --disable-torque-on-exit to let it go limp.

Examples
--------
    python hardware/run_ik_targets.py                      # dry run, q0 = 0
    python hardware/run_ik_targets.py --check --port COM3
    python hardware/run_ik_targets.py --home --port COM3
    python hardware/run_ik_targets.py --port COM3 --execute
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.forward_kinematics import forward_kinematics  # noqa: E402
from src.ik_targets import REACHABLE_GOALS, UNREACHABLE_TARGET  # noqa: E402
from src.inverse_kinematics import inverse_kinematics  # noqa: E402
from src.so101_model import JOINT_LIMITS, JOINT_NAMES, N_JOINTS  # noqa: E402

@dataclass
class Solution:
    name: str
    target: np.ndarray
    q: np.ndarray
    converged: bool
    position_error: float
    orientation_error: float | None


def open_bus(args):
    try:
        import so101_utils
    except ImportError as exc:
        raise SystemExit(
            f"Could not import lerobot/so101_utils: {exc}\n"
            'Install the serial motor support with: pip install "lerobot[serial-motors]"'
        ) from exc
    try:
        calibration = so101_utils.load_calibration(args.robot_id, args.calibration_dir)
    except FileNotFoundError as exc:
        raise SystemExit(
            f"No calibration file found for id={args.robot_id!r}: {exc}\n"
            "Pass --id <name> or --calibration-dir <dir> with a <name>.json file."
        ) from exc
    try:
        return so101_utils.setup_motors(calibration, args.port), so101_utils.move
    except Exception as exc:
        raise SystemExit(
            f"Could not connect to {args.port}: {exc}\n"
            "Check that the arm is powered, the port is correct and the "
            "calibration matches this arm."
        ) from exc


def read_state(bus):
    obs = bus.sync_read("Present_Position")
    q = np.radians([float(obs[name]) for name in JOINT_NAMES])
    gripper = float(obs.get("gripper", 0.0))
    return q, gripper


def pose_errors(target, q):
    T = forward_kinematics(q)
    p_target = target[:3, 3] if target.shape == (4, 4) else target
    e_pos = float(np.linalg.norm(p_target - T[:3, 3]))
    e_rot = None
    if target.shape == (4, 4):
        e_rot = float(Rotation.from_matrix(
            target[:3, :3] @ T[:3, :3].T).magnitude())
    return e_pos, e_rot


def solve_target(name, q_goal, mode, q0):
    T_target = forward_kinematics(q_goal)
    target = T_target[:3, 3] if mode == "position" else T_target
    result = inverse_kinematics(target, q0)
    return Solution(name, target, result.q, result.converged,
                    result.position_error, result.orientation_error)


def solve_unreachable(q0):
    result = inverse_kinematics(UNREACHABLE_TARGET, q0)
    return Solution("U", UNREACHABLE_TARGET, result.q, result.converged,
                    result.position_error, None)


def print_solution(sol):
    rot = "free" if sol.orientation_error is None else f"{sol.orientation_error:.2e} rad"
    print(f"{sol.name}: converged={sol.converged} "
          f"pos_err={sol.position_error:.2e} m rot_err={rot}")
    print(f"  q [deg] = {np.array2string(np.degrees(sol.q), precision=2)}")


def print_state(bus, args):
    q, gripper = read_state(bus)
    T = forward_kinematics(q)
    T_home = forward_kinematics(np.zeros(N_JOINTS))
    inside = bool(
        np.all(q >= JOINT_LIMITS[:, 0] - 0.05)
        and np.all(q <= JOINT_LIMITS[:, 1] + 0.05)
    )
    print(f"calibration id : {args.robot_id}")
    print(f"current q [rad]: {np.array2string(q, precision=4)}")
    print("current q [deg]:")
    for name, qi in zip(JOINT_NAMES, q):
        print(f"  {name:>13}: {np.degrees(qi):8.2f}")
    print(f"FK position [m]: {np.array2string(T[:3, 3], precision=4)}")
    print(f"home position [m]: {np.array2string(T_home[:3, 3], precision=4)}")
    print(f"distance from home [m]: {np.linalg.norm(T[:3, 3] - T_home[:3, 3]):.4f}")
    print(f"gripper [0-100]: {gripper:.1f}")
    print(f"inside URDF limits: {inside}")


def go_home(bus, move_fn, args):
    _, gripper = read_state(bus)
    print("current state:")
    print_state(bus, args)
    print(f"\nMove to the base pose q = 0 over {args.duration:.1f} s?")
    print("The base pose is the calibration pose: upper arm up, forearm forward.")
    print("Keep the workspace clear and the power switch within reach.")
    if not args.yes:
        input("Press Enter to start (Ctrl+C aborts): ")
    move_to(bus, move_fn, np.zeros(N_JOINTS), gripper, args.duration)
    time.sleep(args.settle)
    q_home, _ = read_state(bus)
    deviation = float(np.linalg.norm(np.degrees(q_home)))
    print(f"measured q [deg]: {np.array2string(np.degrees(q_home), precision=2)}")
    print(f"deviation from base pose [deg]: {deviation:.2f}")
    if deviation > 5.0:
        print("WARNING: the arm did not reach the base pose; check the joint limits and calibration.")


def move_to(bus, move_fn, q_to, gripper, duration):
    target = {name: float(np.degrees(q_to[j]))
              for j, name in enumerate(JOINT_NAMES)}
    target["gripper"] = float(gripper)
    move_fn(bus, target, duration)


def report_measured(bus, solution, q_command):
    q_measured, gripper = read_state(bus)
    e_pos, e_rot = pose_errors(solution.target, q_measured)
    tracking = float(np.linalg.norm(np.degrees(q_measured - q_command)))
    rot = "free" if e_rot is None else f"{e_rot:.2e} rad"
    print(f"  measured: pos_err={e_pos:.2e} m rot_err={rot} "
          f"joint_tracking={tracking:.1f} deg")
    if e_pos > 0.02 or tracking > 10.0:
        print("  WARNING: large tracking error; stop and check the calibration "
              "id/zero and joint directions.")
    return q_measured, gripper


def execute(bus, move_fn, args):
    q_current, gripper = read_state(bus)
    print(f"start q [deg]: {np.array2string(np.degrees(q_current), precision=2)}")
    for name, angles in REACHABLE_GOALS.items():
        sol = solve_target(name, np.array(angles, dtype=float), args.mode, q_current)
        print_solution(sol)
        if not sol.converged:
            print(f"  skip target {name}: IK did not converge from the current configuration")
            continue
        move_to(bus, move_fn, sol.q, gripper, args.duration)
        time.sleep(args.settle)
        q_current, gripper = report_measured(bus, sol, sol.q)
    if args.include_unreachable:
        sol = solve_unreachable(q_current)
        print_solution(sol)
        move_to(bus, move_fn, sol.q, gripper, args.duration)
        time.sleep(args.settle)
        report_measured(bus, sol, sol.q)
        print("  U is expected to stop short of the target.")


def dry_run(args):
    q = np.zeros(N_JOINTS) if args.q0 is None else np.asarray(args.q0, dtype=float)
    print("DRY RUN: no hardware connection.")
    print(f"q0 [deg]: {np.array2string(np.degrees(q), precision=2)}")
    for name, angles in REACHABLE_GOALS.items():
        sol = solve_target(name, np.array(angles, dtype=float), args.mode, q)
        print_solution(sol)
        if sol.converged:
            q = sol.q
    if args.include_unreachable:
        print_solution(solve_unreachable(q))
    print("\nRun with --execute --port <port> --id <calibration-name> to move the arm.")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="serial port, for example COM3")
    ap.add_argument("--id", dest="robot_id", default="hk_robot",
                    help="calibration name, loads calibration_files/<id>.json")
    ap.add_argument("--calibration-dir",
                    help="directory containing <id>.json "
                         "(default: calibration_files next to so101_utils.py)")
    ap.add_argument("--mode", choices=("position", "pose"), default="pose")
    ap.add_argument("--duration", type=float, default=2.0,
                    help="seconds per target")
    ap.add_argument("--settle", type=float, default=0.5,
                    help="seconds to wait after each target before measuring")
    ap.add_argument("--q0", type=float, nargs=N_JOINTS, default=None,
                    help="dry-run initial joint guess [rad]")
    ap.add_argument("--check", action="store_true",
                    help="connect, print the current state and exit")
    ap.add_argument("--home", action="store_true",
                    help="connect and move slowly to the base pose q = 0, then exit")
    ap.add_argument("--execute", action="store_true",
                    help="actually move the arm through the targets")
    ap.add_argument("--include-unreachable", action="store_true",
                    help="also attempt the unreachable target U")
    ap.add_argument("--yes", action="store_true", help="skip the start confirmation")
    ap.add_argument("--disable-torque-on-exit", action="store_true",
                    help="let the arm go limp on exit")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.check and args.home:
        raise SystemExit("Choose only one of --check and --home.")
    if args.home and args.execute:
        raise SystemExit("Run --home first, then --execute in a separate command.")
    if not args.execute and not args.check and not args.home:
        dry_run(args)
        return
    if not args.port:
        raise SystemExit("--port is required with --check, --home or --execute")

    print("Support the arm: so101_utils briefly releases torque while configuring the motors.")
    bus, move_fn = open_bus(args)
    try:
        if args.check:
            print_state(bus, args)
            return
        if args.home:
            go_home(bus, move_fn, args)
            return
        print("The arm will move through the reachable targets A-E.")
        if args.include_unreachable:
            print("It will then attempt the unreachable target U.")
        print("Keep the workspace clear and the power switch within reach.")
        if not args.yes:
            input("Press Enter to start (Ctrl+C aborts): ")
        execute(bus, move_fn, args)
    finally:
        bus.disconnect(disable_torque=args.disable_torque_on_exit)


if __name__ == "__main__":
    main()
