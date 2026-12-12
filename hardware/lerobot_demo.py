"""Preview the SO-101 figure-eight commands or read calibrated joint positions."""

import argparse
from math import isfinite

from src.so101_model import JOINT_NAMES


def dry_run() -> None:
    """Build and summarize the model-space commands using the MuJoCo demo settings."""
    import numpy as np

    from simulation.figure_eight_demo import (
        DURATION_S,
        HALF_HEIGHT_M,
        HALF_WIDTH_M,
        MAX_JOINT_STEP_RAD,
        PLAN_SAMPLES,
        TILT_RAD,
    )
    from simulation.mujoco_demo import START_Q
    from src.forward_kinematics import forward_kinematics
    from src.robot_control import plan_cartesian_waypoints
    from src.so101_model import JOINT_LIMITS
    from src.trajectory import figure_eight, interpolate_joint_path

    center = forward_kinematics(START_Q)[:3, 3]
    waypoints = figure_eight(
        center,
        np.linspace(0.0, 1.0, PLAN_SAMPLES),
        half_width_m=HALF_WIDTH_M,
        half_height_m=HALF_HEIGHT_M,
        tilt_rad=TILT_RAD,
    )
    joint_plan, residuals = plan_cartesian_waypoints(
        waypoints[1:], START_Q, position_tol=2e-5, max_joint_step=MAX_JOINT_STEP_RAD
    )

    # Sample a nominal 50 Hz command stream for offline inspection.
    command_hz = 50
    sample_count = int(np.ceil(DURATION_S * command_hz)) + 1
    times = np.linspace(0.0, DURATION_S, sample_count)
    commands = interpolate_joint_path(joint_plan, times / DURATION_S)
    lower, upper = JOINT_LIMITS.T
    margins = np.minimum(commands - lower, upper - commands)
    if not np.all(np.isfinite(commands)) or np.any(margins < 0.0):
        raise ValueError("The sampled commands are non-finite or exceed model joint limits.")

    peak_speed = np.max(
        np.abs(np.diff(commands, axis=0)) / np.diff(times)[:, None], axis=0
    )
    print("Dry run using model joint angles. No hardware connection.")
    print(f"Planned waypoints     {len(joint_plan)}")
    print(f"Command samples       {len(commands)} over {DURATION_S:g} s")
    print(f"Maximum IK residual   {residuals.max() * 1000:.3f} mm")
    for name, margin, speed in zip(
        JOINT_NAMES, np.rad2deg(margins.min(axis=0)), np.rad2deg(peak_speed)
    ):
        print(
            f"{name:<15}  model limit margin {margin:7.2f} deg"
            f"  peak command speed {speed:7.2f} deg/s"
        )
    print("PASS: offline command sequence is within model joint limits.")


def read_joint_positions(port: str, robot_id: str) -> dict[str, tuple[int, float]]:
    """Return each arm joint's motor ID and position in LeRobot degrees."""
    try:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    except ImportError as error:
        raise RuntimeError(f"Could not import the LeRobot SO-101 SDK: {error}") from error

    robot = SO101Follower(SO101FollowerConfig(port=port, id=robot_id, use_degrees=True))
    bus = robot.bus

    for name in JOINT_NAMES:
        motor = bus.motors.get(name)
        calibration = robot.calibration.get(name)
        if motor is None or calibration is None or calibration.id != motor.id:
            raise RuntimeError(
                f"Calibration for robot ID '{robot_id}' is missing or has "
                f"the wrong motor ID for {name}."
            )

    try:
        # The robot-level connect method also configures the motors.
        bus.connect()
        if not robot.is_calibrated:
            raise RuntimeError("The saved calibration differs from the motor settings.")
        positions = bus.sync_read("Present_Position", list(JOINT_NAMES), num_retry=2)
        joints = {
            name: (bus.motors[name].id, float(positions[name]))
            for name in JOINT_NAMES
            if name in positions
        }
        if len(joints) != len(JOINT_NAMES) or not all(
            isfinite(position) for _, position in joints.values()
        ):
            raise RuntimeError("One or more joint positions were missing or non-finite.")
        return joints
    finally:
        if bus.is_connected:
            bus.disconnect(disable_torque=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Preview the offline commands.")
    parser.add_argument("--port", help="Follower serial port, e.g. COM5.")
    parser.add_argument("--id", help="ID used when calibrating this arm.")
    args = parser.parse_args()

    if args.dry_run:
        if args.port is not None or args.id is not None:
            parser.error("--dry-run does not take --port or --id.")
        try:
            dry_run()
        except ValueError as error:
            parser.exit(1, f"SO-101 dry run failed: {error}\n")
        return

    if not args.port or not args.id:
        parser.error("Joint readback requires both --port and --id.")

    try:
        joints = read_joint_positions(args.port, args.id)
    except (OSError, RuntimeError) as error:
        parser.exit(1, f"SO-101 readback failed: {error}\n")

    print(f"{'Joint':<16} {'Motor ID':>8} {'LeRobot position [deg]':>22}")
    for name, (motor_id, position) in joints.items():
        print(f"{name:<16} {motor_id:8d} {position:22.3f}")


if __name__ == "__main__":
    main()
