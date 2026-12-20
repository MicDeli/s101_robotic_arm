"""Preview, read back, or home then run the SO-101 figure-eight trajectory."""

import argparse
from math import isfinite
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.so101_model import JOINT_NAMES  # noqa: E402

COMMAND_HZ = 50.0
MEASUREMENT_HZ = 10.0
SETTLE_TIME_S = 0.5
DEFAULT_PLOT_OUTPUT = ROOT / "results/figures/figure_eight_tracking_hardware.png"
DEFAULT_DATA_OUTPUT = ROOT / "results/data/figure_eight_tracking_hardware.csv"


def open_bus(port: str, robot_id: str, calibration_dir: str | None = None):
    try:
        import so101_utils
    except ImportError as error:
        raise RuntimeError(f"Could not import lerobot/so101_utils: {error}") from error
    try:
        calibration = so101_utils.load_calibration(robot_id, calibration_dir)
    except FileNotFoundError as error:
        raise RuntimeError(
            f"No calibration file found for id='{robot_id}': {error}\n"
            "Pass --id <name> or --calibration-dir <dir> with a <name>.json file."
        ) from error
    try:
        return so101_utils.setup_motors(calibration, port)
    except Exception as error:
        raise RuntimeError(
            f"Could not connect to {port}: {error}\n"
            "Check that the arm is powered, the port is correct and the "
            "calibration matches this arm."
        ) from error


def read_state(bus):
    import numpy as np

    obs = bus.sync_read("Present_Position")
    q = np.radians([float(obs[name]) for name in JOINT_NAMES])
    gripper = float(obs.get("gripper", 0.0))
    return q, gripper


def build_figure_eight(start_q, duration):
    """Plan the figure-eight from start_q and sample the 50 Hz command stream."""
    import numpy as np

    from simulation.mujoco_demo import (
        HALF_HEIGHT_M,
        HALF_WIDTH_M,
        MAX_JOINT_STEP_RAD,
        PLAN_SAMPLES,
        TILT_RAD,
    )
    from src.forward_kinematics import forward_kinematics
    from src.robot_control import plan_cartesian_waypoints
    from src.so101_model import JOINT_LIMITS
    from src.trajectory import figure_eight, interpolate_joint_path

    center = forward_kinematics(start_q)[:3, 3]
    waypoints = figure_eight(
        center,
        np.linspace(0.0, 1.0, PLAN_SAMPLES),
        half_width_m=HALF_WIDTH_M,
        half_height_m=HALF_HEIGHT_M,
        tilt_rad=TILT_RAD,
    )
    joint_plan, residuals = plan_cartesian_waypoints(
        waypoints[1:], start_q, position_tol=2e-5, max_joint_step=MAX_JOINT_STEP_RAD
    )

    sample_count = int(np.ceil(duration * COMMAND_HZ)) + 1
    times = np.linspace(0.0, duration, sample_count)
    commands = interpolate_joint_path(joint_plan, times / duration)
    lower, upper = JOINT_LIMITS.T
    margins = np.minimum(commands - lower, upper - commands)
    if not np.all(np.isfinite(commands)) or np.any(margins < 0.0):
        raise ValueError("The sampled commands are non-finite or exceed model joint limits.")
    return center, joint_plan, residuals, times, commands


def print_plan_summary(center, joint_plan, residuals, times, commands, duration):
    import numpy as np

    from src.so101_model import JOINT_LIMITS

    lower, upper = JOINT_LIMITS.T
    margins = np.minimum(commands - lower, upper - commands)
    peak_speed = np.max(
        np.abs(np.diff(commands, axis=0)) / np.diff(times)[:, None], axis=0
    )
    print(f"Figure-eight center   {np.array2string(center, precision=4)}")
    print(f"Trajectory duration   {duration:g} s")
    print(f"Planned waypoints     {len(joint_plan)}")
    print(f"Command samples       {len(commands)} at {COMMAND_HZ:g} Hz")
    print(f"Maximum IK residual   {residuals.max() * 1000:.3f} mm")
    for name, margin, speed in zip(
        JOINT_NAMES, np.rad2deg(margins.min(axis=0)), np.rad2deg(peak_speed)
    ):
        print(
            f"{name:<15}  model limit margin {margin:7.2f} deg"
            f"  peak command speed {speed:7.2f} deg/s"
        )


def save_hardware_tracking(
    commands,
    measured_q,
    measured_indices,
    measured_times,
    center,
    plot_output,
    data_output,
):
    """Save the measured hardware path and compare it with the commanded loop."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from simulation.mujoco_demo import TILT_RAD
    from src.forward_kinematics import forward_kinematics

    commanded_positions = np.array(
        [forward_kinematics(q)[:3, 3] for q in commands]
    )
    measured_positions = np.array(
        [forward_kinematics(q)[:3, 3] for q in measured_q]
    )
    indices = np.asarray(measured_indices, dtype=int)
    times = np.asarray(measured_times, dtype=float)
    reference = commanded_positions[indices]
    errors_mm = 1000.0 * np.linalg.norm(measured_positions - reference, axis=1)

    data_output = Path(data_output)
    data_output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        data_output,
        np.column_stack(
            (
                times,
                indices,
                reference,
                measured_positions,
                errors_mm,
            )
        ),
        delimiter=",",
        header=(
            "time_s,command_index,"
            "commanded_x_m,commanded_y_m,commanded_z_m,"
            "measured_x_m,measured_y_m,measured_z_m,error_mm"
        ),
        comments="",
    )

    across_axis = np.array([0.0, np.cos(TILT_RAD), np.sin(TILT_RAD)])
    center = np.asarray(center, dtype=float)
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    for path, label, style in (
        (commanded_positions, "Commanded", "-"),
        (measured_positions, "Hardware", "o-"),
    ):
        relative_mm = 1000.0 * (path - center)
        ax.plot(
            relative_mm[:, 0],
            relative_mm @ across_axis,
            style,
            label=label,
            markersize=2.5,
            linewidth=1.2,
        )
    rms_mm = float(np.sqrt(np.mean(errors_mm**2)))
    peak_mm = float(np.max(errors_mm))
    ax.set(
        xlabel="Along base x [mm]",
        ylabel="Across tilted plane [mm]",
        title=f"Hardware figure-eight tracking (RMS {rms_mm:.2f} mm, peak {peak_mm:.2f} mm)",
        aspect="equal",
    )
    ax.grid(alpha=0.3)
    ax.legend()

    plot_output = Path(plot_output)
    plot_output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_output, dpi=180)
    plt.close(fig)
    return rms_mm, peak_mm, data_output, plot_output


def dry_run(duration: float | None = None) -> None:
    """Build and summarize the model-space commands using the MuJoCo demo settings."""
    from simulation.mujoco_demo import DURATION_S, START_Q

    duration = DURATION_S if duration is None else duration
    center, joint_plan, residuals, times, commands = build_figure_eight(
        START_Q, duration
    )
    print("Dry run using model joint angles. No hardware connection.")
    print_plan_summary(center, joint_plan, residuals, times, commands, duration)
    print("PASS: offline command sequence is within model joint limits.")


def read_joint_positions(
    port: str, robot_id: str, calibration_dir: str | None = None
) -> dict[str, tuple[int, float]]:
    """Return each arm joint's motor ID and position in LeRobot degrees."""
    bus = open_bus(port, robot_id, calibration_dir)
    try:
        positions = bus.sync_read("Present_Position")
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
        bus.disconnect(disable_torque=False)


def execute_on_robot(args) -> None:
    import numpy as np
    import so101_utils

    from simulation.mujoco_demo import DURATION_S
    from src.forward_kinematics import forward_kinematics

    duration = DURATION_S if args.duration is None else args.duration
    robot_id = args.id or "hk_robot"
    print("Support the arm: so101_utils briefly releases torque while configuring the motors.")
    bus = open_bus(args.port, robot_id, args.calibration_dir)
    try:
        q_start, gripper = read_state(bus)
        if not np.all(np.isfinite(q_start)) or not np.isfinite(gripper):
            raise RuntimeError("Measured joint state is not finite.")
        print(f"Current q [deg]: {np.array2string(np.degrees(q_start), precision=2)}")
        print(f"Gripper [0-100]: {gripper:.1f}")
        print(
            f"This run will first move to the home pose (q = 0) over "
            f"{args.home_duration:g} s, then draw the figure-eight from the "
            "measured home pose."
        )
        print("Keep the workspace clear and the power switch within reach.")
        if not args.yes:
            input(
                "Press Enter to move home and start the figure-eight "
                "(Ctrl+C aborts): "
            )

        home_target = {name: 0.0 for name in JOINT_NAMES}
        home_target["gripper"] = float(gripper)
        print(f"Moving to home pose over {args.home_duration:g} s ...")
        so101_utils.move(bus, home_target, args.home_duration)
        time.sleep(SETTLE_TIME_S)

        q_home, gripper_home = read_state(bus)
        if not np.all(np.isfinite(q_home)) or not np.isfinite(gripper_home):
            raise RuntimeError("Measured home state is not finite.")
        home_deviation = float(np.degrees(np.linalg.norm(q_home)))
        print(f"Measured home q [deg]: {np.array2string(np.degrees(q_home), precision=2)}")
        print(f"Home deviation [deg]: {home_deviation:.2f}")
        print(f"Gripper [0-100]: {gripper_home:.1f} (held)")
        if home_deviation > 5.0:
            print(
                "WARNING: the arm did not reach the home pose cleanly; "
                "check the calibration zero, joint directions and clearance."
            )

        try:
            center, joint_plan, residuals, times, commands = build_figure_eight(
                q_home, duration
            )
        except ValueError as error:
            raise RuntimeError(
                f"Could not plan the figure-eight from the home pose: {error}\n"
                "Check the arm's clearance and calibration, then try again."
            ) from error

        print("Figure-eight planned from the measured home pose.")
        print_plan_summary(center, joint_plan, residuals, times, commands, duration)
        print("Drawing the figure-eight trajectory ...")

        measurement_stride = max(1, int(round(COMMAND_HZ / MEASUREMENT_HZ)))
        measured_q = [q_home]
        measured_indices = [0]
        measured_times = [0.0]

        wall_start = time.perf_counter()
        for index in range(len(commands)):
            target = {
                name: float(np.degrees(commands[index, axis]))
                for axis, name in enumerate(JOINT_NAMES)
            }
            target["gripper"] = float(gripper_home)
            bus.sync_write("Goal_Position", target, normalize=True)
            if index > 0 and index % measurement_stride == 0:
                q_measured, _ = read_state(bus)
                if np.all(np.isfinite(q_measured)):
                    measured_q.append(q_measured)
                    measured_indices.append(index)
                    measured_times.append(time.perf_counter() - wall_start)
            remaining = wall_start + index / COMMAND_HZ - time.perf_counter()
            if remaining > 0.0:
                time.sleep(remaining)

        time.sleep(SETTLE_TIME_S)
        q_end, gripper_end = read_state(bus)
        if not np.all(np.isfinite(q_end)):
            raise RuntimeError("Final joint state is not finite.")
        measured_q.append(q_end)
        measured_indices.append(len(commands) - 1)
        measured_times.append(time.perf_counter() - wall_start)
        tracking_error = float(np.max(np.abs(q_end - joint_plan[-1])))
        endpoint_error = float(
            np.linalg.norm(forward_kinematics(q_end)[:3, 3] - center)
        )
        print(f"Final measured q [deg]: {np.array2string(np.degrees(q_end), precision=2)}")
        print(f"Final gripper [0-100]: {gripper_end:.1f}")
        print(f"Final joint tracking error [deg]: {np.degrees(tracking_error):.2f}")
        print(f"Final endpoint error [mm]: {endpoint_error * 1000:.2f}")
        try:
            rms_mm, peak_mm, data_path, plot_path = save_hardware_tracking(
                commands,
                measured_q,
                measured_indices,
                measured_times,
                center,
                args.plot_output,
                args.data_output,
            )
            print(f"Hardware RMS tracking error [mm]: {rms_mm:.2f}")
            print(f"Hardware peak tracking error [mm]: {peak_mm:.2f}")
            print(f"Saved hardware tracking data to {data_path}")
            print(f"Saved hardware tracking plot to {plot_path}")
        except (ImportError, OSError) as error:
            print(f"WARNING: could not save hardware tracking output: {error}")
        if tracking_error > np.deg2rad(10.0) or endpoint_error > 0.02:
            print(
                "WARNING: large final error; check the calibration zero, "
                "joint directions and clearance."
            )
    finally:
        bus.disconnect(disable_torque=args.disable_torque_on_exit)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Preview the offline commands.")
    parser.add_argument(
        "--execute", action="store_true",
        help="Move to the home pose, then run the figure-eight on the connected arm.",
    )
    parser.add_argument("--port", help="Follower serial port, e.g. COM3.")
    parser.add_argument(
        "--id",
        help="Calibration name, loads calibration_files/<id>.json (default: hk_robot).",
    )
    parser.add_argument("--calibration-dir", help="Directory containing <id>.json.")
    parser.add_argument(
        "--duration", type=float, default=None,
        help="Figure-eight duration in seconds (default: 8).",
    )
    parser.add_argument(
        "--home-duration", type=float, default=2.0,
        help="Seconds to move to the home pose before the figure-eight (default: 2).",
    )
    parser.add_argument(
        "--plot-output", type=Path, default=DEFAULT_PLOT_OUTPUT,
        help="Hardware tracking plot path (default: results/figures/figure_eight_tracking_hardware.png).",
    )
    parser.add_argument(
        "--data-output", type=Path, default=DEFAULT_DATA_OUTPUT,
        help="Hardware tracking CSV path (default: results/data/figure_eight_tracking_hardware.csv).",
    )
    parser.add_argument("--yes", action="store_true", help="Skip the start confirmation.")
    parser.add_argument(
        "--disable-torque-on-exit", action="store_true",
        help="Let the arm go limp on exit.",
    )
    args = parser.parse_args()

    if args.duration is not None and args.duration <= 0:
        parser.error("--duration must be positive.")
    if args.home_duration <= 0:
        parser.error("--home-duration must be positive.")
    if args.dry_run and args.execute:
        parser.error("Choose only one of --dry-run and --execute.")

    if args.dry_run:
        if args.port is not None or args.id is not None:
            parser.error("--dry-run does not take --port or --id.")
        try:
            dry_run(args.duration)
        except ValueError as error:
            parser.exit(1, f"SO-101 dry run failed: {error}\n")
        return

    if not args.port:
        parser.error("--port is required for readback or --execute.")
    robot_id = args.id or "hk_robot"
    if args.execute:
        try:
            execute_on_robot(args)
        except (OSError, RuntimeError) as error:
            parser.exit(1, f"SO-101 execution failed: {error}\n")
        return

    try:
        joints = read_joint_positions(args.port, robot_id, args.calibration_dir)
    except (OSError, RuntimeError) as error:
        parser.exit(1, f"SO-101 readback failed: {error}\n")

    print(f"{'Joint':<16} {'Motor ID':>8} {'LeRobot position [deg]':>22}")
    for name, (motor_id, position) in joints.items():
        print(f"{name:<16} {motor_id:8d} {position:22.3f}")


if __name__ == "__main__":
    main()
