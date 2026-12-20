"""Prompt for a Cartesian position and move the physical SO-101 to it."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hardware.lerobot_demo import (  # noqa: E402
    COMMAND_HZ,
    SETTLE_TIME_S,
    open_bus,
    read_state,
)
from src.robot_control import (  # noqa: E402
    evaluate_target,
    prompt_and_plan_cartesian_target,
)
from src.so101_model import JOINT_NAMES  # noqa: E402


def print_plan(plan) -> None:
    print(f"Target position [m]  {np.array2string(plan.target_position, precision=5)}")
    print(f"IK iterations        {plan.ik_result.iterations}")
    print(f"IK residual          {plan.ik_result.position_error * 1000:.3f} mm")
    print(f"Joint solution [deg] {np.array2string(np.degrees(plan.goal_q), precision=2)}")
    print(
        f"Trajectory           {plan.duration:g} s, "
        f"{len(plan.commands)} samples at {plan.command_hz:g} Hz"
    )


def execute_on_robot(args) -> None:
    print("Support the arm: so101_utils briefly releases torque while configuring the motors.")
    bus = open_bus(args.port, args.id, args.calibration_dir)
    try:
        q_start, gripper = read_state(bus)
        if not np.all(np.isfinite(q_start)) or not np.isfinite(gripper):
            raise RuntimeError("Measured joint state is not finite.")
        print(f"Current q [deg]: {np.array2string(np.degrees(q_start), precision=2)}")
        print(f"Gripper [0-100]: {gripper:.1f}")

        plan = prompt_and_plan_cartesian_target(
            q_start,
            duration=args.duration,
            command_hz=COMMAND_HZ,
        )
        print_plan(plan)
        print("Keep the workspace clear and the power switch within reach.")
        if not args.yes:
            input("Press Enter to move to the target (Ctrl+C aborts): ")

        wall_start = time.perf_counter()
        for index, command in enumerate(plan.commands):
            target = {
                name: float(np.degrees(command[axis]))
                for axis, name in enumerate(JOINT_NAMES)
            }
            target["gripper"] = float(gripper)
            bus.sync_write("Goal_Position", target, normalize=True)
            remaining = wall_start + index / COMMAND_HZ - time.perf_counter()
            if remaining > 0.0:
                time.sleep(remaining)

        time.sleep(SETTLE_TIME_S)
        q_end, gripper_end = read_state(bus)
        if not np.all(np.isfinite(q_end)):
            raise RuntimeError("Final joint state is not finite.")

        evaluation = evaluate_target(
            plan.target, q_end, position_tol=args.reach_position_tol
        )
        print(f"Final measured q [deg]: {np.array2string(np.degrees(q_end), precision=2)}")
        print(f"Final gripper [0-100]: {gripper_end:.1f}")
        print(f"Final position error [mm]: {evaluation.position_error * 1000:.2f}")
        print("Orientation: free (position target)")
        if not evaluation.reached:
            raise RuntimeError(
                "FAIL: the target was not reached within "
                f"{args.reach_position_tol * 1000:.1f} mm."
            )
        print("PASS: the target was reached.")
    finally:
        bus.disconnect(disable_torque=args.disable_torque_on_exit)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="Follower serial port, e.g. COM3.")
    parser.add_argument(
        "--id", default="hk_robot",
        help="Calibration name, loads calibration_files/<id>.json.",
    )
    parser.add_argument("--calibration-dir", help="Directory containing <id>.json.")
    parser.add_argument(
        "--duration", type=float, default=2.0,
        help="Trajectory duration in seconds (default: 2).",
    )
    parser.add_argument(
        "--reach-position-tol", type=float, default=0.01,
        help="Final position tolerance in metres (default: 0.01).",
    )
    parser.add_argument("--yes", action="store_true", help="Skip the start confirmation.")
    parser.add_argument(
        "--disable-torque-on-exit", action="store_true",
        help="Let the arm go limp on exit.",
    )
    args = parser.parse_args()
    if not np.isfinite(args.duration) or args.duration <= 0.0:
        parser.error("--duration must be positive and finite.")
    if not np.isfinite(args.reach_position_tol) or args.reach_position_tol <= 0.0:
        parser.error("--reach-position-tol must be positive and finite.")
    return args


def main() -> None:
    args = parse_args()
    try:
        execute_on_robot(args)
    except (OSError, RuntimeError) as error:
        raise SystemExit(f"SO-101 Cartesian target failed: {error}") from error


if __name__ == "__main__":
    main()
