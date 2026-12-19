"""SO-101 hardware CLI entry point: dry-run, telemetry readback, and interactive control."""
from __future__ import annotations

import argparse
from math import isfinite
from pathlib import Path

import numpy as np

from src.so101_model import JOINT_LIMITS, JOINT_NAMES, START_Q


def dry_run() -> None:
    """Build and summarize model-space figure-eight commands without hardware."""
    from src.figure_eight import HALF_HEIGHT_M, HALF_WIDTH_M, MAX_JOINT_STEP_RAD, PLAN_SAMPLES, TILT_RAD
    from src.forward_kinematics import forward_kinematics
    from src.motion_profiles import figure_eight, interpolate_joint_path
    from src.robot_control import plan_cartesian_waypoints

    duration_s = 8.0
    center = forward_kinematics(START_Q)[:3, 3]
    waypoints = figure_eight(
        center, np.linspace(0.0, 1.0, PLAN_SAMPLES),
        half_width_m=HALF_WIDTH_M, half_height_m=HALF_HEIGHT_M, tilt_rad=TILT_RAD,
    )
    joint_plan, residuals = plan_cartesian_waypoints(
        waypoints[1:], START_Q, position_tol=2e-5, max_joint_step=MAX_JOINT_STEP_RAD
    )
    times = np.linspace(0.0, duration_s, int(np.ceil(duration_s * 50)) + 1)
    commands = interpolate_joint_path(joint_plan, times / duration_s)
    lower, upper = JOINT_LIMITS.T
    margins = np.minimum(commands - lower, upper - commands)
    if not np.all(np.isfinite(commands)) or np.any(margins < 0.0):
        raise ValueError("The sampled commands are non-finite or exceed model joint limits.")

    peak_speed = np.max(np.abs(np.diff(commands, axis=0)) / np.diff(times)[:, None], axis=0)
    print("Dry run using model joint angles. No hardware connection.")
    print(f"Planned waypoints     {len(joint_plan)}")
    print(f"Command samples       {len(commands)} over {duration_s:g} s")
    print(f"Maximum IK residual   {residuals.max() * 1000:.3f} mm")
    for name, margin, speed in zip(JOINT_NAMES, np.rad2deg(margins.min(axis=0)), np.rad2deg(peak_speed)):
        print(f"{name:<15}  model limit margin {margin:7.2f} deg  peak command speed {speed:7.2f} deg/s")
    print("PASS: offline command sequence is within model joint limits.")


def read_joint_positions(port: str, robot_id: str) -> dict[str, tuple[int, float]]:
    """Return each arm joint's motor ID and position in LeRobot degrees."""
    from hardware.bus_interface import FeetechBusBackend

    backend = FeetechBusBackend(port, robot_id)
    backend.connect()
    try:
        positions = backend.bus.sync_read("Present_Position", list(JOINT_NAMES), num_retry=2)
        joints = {
            name: (backend.bus.motors[name].id, float(positions[name]))
            for name in JOINT_NAMES if name in positions
        }
        if len(joints) != len(JOINT_NAMES) or not all(isfinite(pos) for _, pos in joints.values()):
            raise RuntimeError("One or more joint positions were missing or non-finite.")
        return joints
    finally:
        backend.disconnect(disable_torque=False)


def print_telemetry_snapshot(port: str, robot_id: str) -> None:
    """Read and print full 6-servo diagnostic telemetry without changing torque."""
    from hardware.bus_interface import FeetechBusBackend

    backend = FeetechBusBackend(port, robot_id)
    backend.connect()
    try:
        snap = backend.read_servo_snapshot()
        print(
            f"{'Servo':<14} {'ID':>3} {'Pos':>9} {'Goal':>9} {'Trq':>4} "
            f"{'Volt[V]':>8} {'Temp[C]':>8} {'Load':>7} {'Cur[mA]':>9} {'P/D':>7}"
        )
        for name, row in snap.items():
            cur_str = "N/A" if row["current_ma"] is None else f"{row['current_ma']:9.1f}"
            print(
                f"{name:<14} {row['motor_id']:3d} {row['present_pos']:9.2f} {row['goal_pos']:9.2f} "
                f"{row['torque_enable']:4d} {row['voltage_v']:8.2f} {row['temp_c']:8.1f} "
                f"{row['load_ratio']:7.3f} {cur_str} {row['p_gain']:3d}/{row['d_gain']:<3d}"
            )
    finally:
        backend.disconnect(disable_torque=False)


def _build_controller(args: argparse.Namespace):
    from hardware.bus_interface import FeetechBusBackend
    from src.compensation import CompensationProfile, GravityCompensationFeedforward
    from src.config import PayloadConfig, RobotSystemConfig
    from src.controller import RobotController
    from src.dynamics import SO101Dynamics

    profile = CompensationProfile.load(Path(args.compensation)) if args.compensation else None
    zero_deg = np.asarray(profile.binding["zero_deg"], dtype=float) if profile else None
    sign = np.asarray(profile.binding["sign"], dtype=float) if profile else None

    backend = FeetechBusBackend(args.port, args.id, zero_deg=zero_deg, sign=sign)
    backend.connect()

    cfg = RobotSystemConfig()
    cfg.dynamics.payload = PayloadConfig(mass_kg=args.payload_kg)
    cfg.trajectory.max_joint_vel_rad_s = 0.65
    cfg.trajectory.max_joint_acc_rad_s2 = 2.0
    cfg.trajectory.max_cartesian_vel_m_s = 0.08
    dynamics = SO101Dynamics(cfg.dynamics)
    ff = GravityCompensationFeedforward(dynamics, profile, enabled=True) if profile else None
    cal_limits = backend.calibrated_limits_rad()
    joint_limits = np.column_stack([
        np.maximum(JOINT_LIMITS[:, 0], cal_limits[:, 0]),
        np.minimum(JOINT_LIMITS[:, 1], cal_limits[:, 1]),
    ])
    return backend, RobotController(
        backend, cfg, dynamics=dynamics, compensation=ff, joint_limits=joint_limits, realtime=True
    )


def run_interactive(args: argparse.Namespace) -> None:
    """Mode D interactive CLI loop preserving torque across commands."""
    backend, ctrl = _build_controller(args)
    print(
        "Interactive Mode D ready. Enter XYZ [mm] directly (e.g. '280 0 180'), "
        "or J/RRT <5 deg>, JOG <dx dy dz mm>, HOME, SPEED <scale>, PAYLOAD <kg>, "
        "OBSTACLE ..., POS, STATUS, RECOVER, EXIT."
    )
    try:
        while True:
            try:
                line = input("SO101> ")
            except EOFError:
                break
            res = ctrl.execute_interactive_command(line)
            if res is None:
                break
            print(f"[{'OK' if res.success else 'ERR'}] {res.message}")
    finally:
        backend.disconnect(disable_torque=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="Preview the offline commands.")
    parser.add_argument("--port", help="Follower serial port, e.g. COM10.")
    parser.add_argument("--id", help="ID used when calibrating this arm, e.g. miqi_bot.")
    parser.add_argument("--telemetry", action="store_true", help="Read full 6-servo telemetry snapshot.")
    parser.add_argument("--interactive", action="store_true", help="Run interactive Mode D controller.")
    parser.add_argument("--move-joints", type=float, nargs=5, metavar=("J1", "J2", "J3", "J4", "J5"),
                        help="Move to 5 joint angles [deg].")
    parser.add_argument("--move-cartesian", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="Move end-effector to XYZ [mm] in base frame.")
    parser.add_argument("--use-rrt", action="store_true", help="Plan joint move with 5D RRT*.")
    parser.add_argument("--payload-kg", type=float, default=0.0, help="Configured payload mass [kg].")
    parser.add_argument("--compensation", default=None, help="Optional calibrated compensation JSON path.")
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
        parser.error("Hardware operations require both --port and --id.")

    if args.telemetry:
        print_telemetry_snapshot(args.port, args.id)
        return
    if args.interactive:
        run_interactive(args)
        return
    if args.move_joints is not None or args.move_cartesian is not None:
        backend, ctrl = _build_controller(args)
        try:
            if args.move_joints is not None:
                q_rad = np.deg2rad(args.move_joints)
                res = ctrl.move_joints_rrt(q_rad) if args.use_rrt else ctrl.move_joints_direct(q_rad)
            else:
                res = ctrl.move_cartesian(np.asarray(args.move_cartesian, dtype=float) / 1000.0)
            print(f"{'PASS' if res.success else 'FAIL'}: {res.message}")
            if res.metrics:
                print(
                    f"RMS joint err={np.rad2deg(res.metrics.joint_rms_error_rad):.2f} deg, "
                    f"RMS cart err={res.metrics.cartesian_rms_error_m*1000:.2f} mm, "
                    f"min clearance={res.metrics.min_collision_clearance_m*1000:.1f} mm"
                )
        finally:
            backend.disconnect(disable_torque=False)
        return

    try:
        joints = read_joint_positions(args.port, args.id)
    except (OSError, RuntimeError) as error:
        parser.exit(1, f"SO-101 readback failed: {error}\n")
    print(f"{'Joint':<16} {'Motor ID':>8} {'LeRobot position [deg]':>22}")
    for name, (motor_id, position) in joints.items():
        print(f"{name:<16} {motor_id:8d} {position:22.3f}")


if __name__ == "__main__":
    main()
