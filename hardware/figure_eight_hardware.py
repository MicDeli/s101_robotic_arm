"""Run the tilted Cartesian figure eight on a real SO-101 using the full modular control stack.

Examples (from ``s101_robotic_arm`` with ``PYTHONPATH="."``)::

    python -m hardware.figure_eight_hardware --dry-run
    python -m hardware.figure_eight_hardware --sim
    python -m hardware.figure_eight_hardware --port COM10 --id miqi_bot --yes
    python -m hardware.figure_eight_hardware --port COM10 --id miqi_bot --loops 2
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hardware.motion import transfer_degrees  # noqa: E402
from src.collision import CollisionChecker, SphereObstacle  # noqa: E402
from src.compensation import CompensationProfile, GravityCompensationFeedforward  # noqa: E402
from src.config import PayloadConfig, RobotSystemConfig  # noqa: E402
from src.controller import RobotController  # noqa: E402
from src.dynamics import SO101Dynamics  # noqa: E402
from src.figure_eight import (  # noqa: E402
    HALF_HEIGHT_M,
    HALF_WIDTH_M,
    TILT_RAD,
    build_figure_eight_trajectory,
)
from src.safety import SafetyManager  # noqa: E402
from src.so101_model import JOINT_LIMITS, JOINT_NAMES, N_JOINTS, START_Q  # noqa: E402
from src.state_estimator import model_radians_to_degrees  # noqa: E402
from tools.plot_tracking import save_figure_eight_plots  # noqa: E402

DEFAULT_COMPENSATION_PATH = ROOT / "config" / "miqi_bot.compensation.json"
DEFAULT_DURATION_S = 6.5
CONTROL_HZ = 125.0
TRANSFER_SPEED_DEG_S = 65.0
MIN_TRANSFER_TIME_S = 1.0
SETTLE_TIME_S = 0.8
SERVO_P_GAIN = 32
SERVO_ACCEL = 0
SERVO_MAX_SPEED_DEG_S = 0.0
OUTER_KP = 0.15
OUTER_KI = 1.0
MAX_CORRECTION_DEG = 6.0


def _configure_system(args: argparse.Namespace) -> tuple[RobotSystemConfig, CompensationProfile | None]:
    cfg = RobotSystemConfig()
    cfg.dynamics.payload = PayloadConfig(mass_kg=args.payload_kg)
    cfg.feedback.loop_hz = args.control_hz
    cfg.trajectory.dt = 1.0 / args.control_hz
    if args.no_correction:
        cfg.feedback.kp_outer = cfg.feedback.ki_outer = 0.0
    else:
        cfg.feedback.kp_outer = OUTER_KP
        cfg.feedback.ki_outer = OUTER_KI
        cfg.feedback.deadband_rad = 0.0035
        cfg.feedback.unwind_factor = 3.0
        cfg.feedback.max_trim_rate_rad_s = 0.30
        cfg.feedback.max_correction_rad = float(np.deg2rad(MAX_CORRECTION_DEG))
    cfg.feedback.joint_error_warn_rad = float(np.deg2rad(6.0))
    cfg.feedback.joint_error_fault_rad = float(np.deg2rad(18.0))
    cfg.safety.max_tracking_error_rad = float(np.deg2rad(20.0))
    if args.no_feedforward:
        cfg.feedback.velocity_preview_s = 0.0

    comp_path = Path(args.compensation) if args.compensation else (
        DEFAULT_COMPENSATION_PATH if (not args.no_feedforward and DEFAULT_COMPENSATION_PATH.exists()) else None
    )
    return cfg, (CompensationProfile.load(comp_path) if comp_path else None)


def _run_sim(args, cfg, dynamics, collision, profile, center, traj, plan_time_s) -> None:
    from simulation.mujoco_backend import MujocoBackend

    backend = MujocoBackend(START_Q, dt=1.0 / args.control_hz)
    ff = GravityCompensationFeedforward(dynamics, profile, enabled=True) if profile else None
    ctrl = RobotController(backend, cfg, dynamics=dynamics, collision=collision, compensation=ff, realtime=False)
    val = ctrl.safety.validate_trajectory(traj)
    if not val.safe:
        raise SystemExit(f"FAIL: SafetyManager rejected trajectory: {'; '.join(val.reasons)}")
    ctrl.metrics.reset()
    ctrl.metrics.record_plan(plan_time_s, val.min_clearance_m)
    res = ctrl.execute_trajectory(traj, mode="figure_eight_sim", hold_s=SETTLE_TIME_S, allow_replan=False)
    if not res.success or res.metrics is None:
        raise SystemExit(f"FAIL: simulation execution failed: {res.message}")
    out_dir = ROOT / "results"
    csv_p = ctrl.metrics.save_csv(out_dir / "data" / "figure_eight_sim.csv")
    json_p = ctrl.metrics.save_json(out_dir / "data" / "figure_eight_sim_metrics.json", metrics=res.metrics)
    tfig, sfig = save_figure_eight_plots(center, traj, ctrl, out_dir, tag="sim")
    print(
        f"SIM PASS: cart_rms={res.metrics.cartesian_rms_error_m*1000:.2f} mm, "
        f"max_cart={res.metrics.max_cartesian_error_m*1000:.2f} mm, "
        f"min_clearance={res.metrics.min_collision_clearance_m*1000:.1f} mm, "
        f"peak_tau={res.metrics.estimated_peak_torque_nm:.3f} N*m"
    )
    print(f"Saved {csv_p}, {json_p}, {tfig}, {sfig}")


def _run_hardware(args, cfg, dynamics, collision, profile, center, traj, plan_time_s) -> None:
    from hardware.bus_interface import ARM_LIST, FeetechBusBackend

    zero_deg = np.asarray(profile.binding["zero_deg"], dtype=float) if (profile and args.use_profile_zero) else None
    sign = np.asarray(profile.binding["sign"], dtype=float) if (profile and args.use_profile_zero) else None
    backend = FeetechBusBackend(
        args.port, args.id, p_gain=args.p_gain, servo_acceleration=args.servo_acc,
        max_servo_speed_deg_s=SERVO_MAX_SPEED_DEG_S, zero_deg=zero_deg, sign=sign,
    )
    backend.connect()

    cal_rad = backend.calibrated_limits_rad()
    joint_limits = np.column_stack([np.maximum(JOINT_LIMITS[:, 0], cal_rad[:, 0]), np.minimum(JOINT_LIMITS[:, 1], cal_rad[:, 1])])
    ff = GravityCompensationFeedforward(dynamics, profile, enabled=True) if profile else None
    ctrl = RobotController(backend, cfg, dynamics=dynamics, collision=collision, compensation=ff, joint_limits=joint_limits, realtime=True)

    val = ctrl.safety.validate_trajectory(traj)
    print(
        f"Pre-flight safety: safe={val.safe}, min_clearance={val.min_clearance_m*1000:.1f} mm, "
        f"min_joint_margin={np.rad2deg(val.min_joint_margin_rad):.2f} deg, peak_est_torque={val.peak_estimated_torque_nm:.3f} N*m"
    )
    if not val.safe:
        backend.disconnect(disable_torque=False)
        raise SystemExit(f"ABORT: SafetyManager rejected trajectory: {'; '.join(val.reasons)}")

    snap = backend.read_servo_snapshot()
    rest_deg = np.array([snap[n]["present_pos"] for n in JOINT_NAMES], dtype=float)
    print(
        f"Servos ready: V={[snap[n]['voltage_v'] for n in JOINT_NAMES]} "
        f"T={[snap[n]['temp_c'] for n in JOINT_NAMES]} C | Rest [deg] {np.round(rest_deg, 2).tolist()}"
    )
    if not args.yes:
        input("Clear the workspace around the arm and press ENTER to start (Ctrl+C to cancel)...")

    init_ff = ff.compute_offset(START_Q, np.zeros(N_JOINTS))[1] if ff is not None else np.zeros(N_JOINTS)
    start_goal_deg = model_radians_to_degrees(START_Q + init_ff, backend.zero_deg, backend.sign)
    safe_to_release, res = False, None
    try:
        backend.ensure_torque_enabled()
        init_goal = backend.bus.sync_read("Goal_Position", ARM_LIST, normalize=True, num_retry=2)
        transfer_degrees(
            backend, np.array([init_goal[n] for n in JOINT_NAMES], dtype=float), start_goal_deg, "Approach START_Q",
            speed_deg_s=TRANSFER_SPEED_DEG_S, control_hz=args.control_hz, min_time_s=MIN_TRANSFER_TIME_S, settle_s=0.3,
        )
        ctrl.read_state()
        print(
            f"Running figure eight via RobotController @ {args.control_hz:g} Hz "
            f"(P={args.p_gain}, Acc={args.servo_acc}, KP={cfg.feedback.kp_outer:g}, "
            f"KI={cfg.feedback.ki_outer:g}/s, comp={'ON' if ff else 'OFF'})..."
        )
        ctrl.metrics.reset()
        ctrl.metrics.record_plan(plan_time_s, val.min_clearance_m)
        res = ctrl.execute_trajectory(traj, mode="figure_eight_hardware", hold_s=SETTLE_TIME_S, allow_replan=False)
        safe_to_release = res.success
        if not res.success:
            print(f"Motion stopped: {res.message}")
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    except Exception as error:  # noqa: BLE001
        print(f"\nERROR during motion: {error}")
    finally:
        if args.stay and safe_to_release:
            backend.disconnect(disable_torque=False)
            print("Left at START_Q with torque enabled.")
        else:
            try:
                cur_goal = backend.bus.sync_read("Goal_Position", ARM_LIST, normalize=True, num_retry=2)
                transfer_degrees(
                    backend, np.array([cur_goal[n] for n in JOINT_NAMES], dtype=float), rest_deg, "Return to rest",
                    speed_deg_s=TRANSFER_SPEED_DEG_S, control_hz=args.control_hz, min_time_s=MIN_TRANSFER_TIME_S, settle_s=0.3,
                )
                backend.disconnect(disable_torque=True)
                print("Back at rest, torque released.")
            except Exception as error:  # noqa: BLE001
                print(f"Could not return to rest ({error}); leaving torque ENABLED for safety.")
                backend.disconnect(disable_torque=False)

    if res is None or res.metrics is None or not ctrl.feedback.history:
        raise SystemExit("FAIL: no figure-eight data recorded.")

    out_dir = ROOT / "results"
    csv_p = ctrl.metrics.save_csv(out_dir / "data" / "figure_eight_hardware.csv")
    json_p = ctrl.metrics.save_json(
        out_dir / "data" / "figure_eight_hardware_metrics.json",
        metrics=res.metrics,
        extra={
            "port": args.port, "robot_id": args.id, "loops": args.loops, "duration_per_loop_s": args.duration,
            "p_gain": args.p_gain, "compensation_enabled": ff is not None, "payload_kg": args.payload_kg,
            "safety_events": [e.message for e in ctrl.safety.events],
        },
    )
    track_fig, scene_fig = save_figure_eight_plots(center, traj, ctrl, out_dir, tag="hardware")
    m = res.metrics
    print(f"Samples {m.samples} | Est latency {m.mean_estimation_latency_ms:.2f} ms | Comm latency {m.mean_comm_latency_ms:.2f} ms")
    print(f"Joint RMS error          {np.rad2deg(m.joint_rms_error_rad):.2f} deg (max {np.rad2deg(m.max_joint_error_rad):.2f} deg)")
    print(f"Cartesian RMS error      {m.cartesian_rms_error_m * 1000:.2f} mm (peak {m.max_cartesian_error_m * 1000:.2f} mm)")
    print(f"Final holding error      {m.position_holding_error_m * 1000:.2f} mm")
    print(f"Min collision clearance  {m.min_collision_clearance_m * 1000:.1f} mm | Min joint margin {np.rad2deg(m.min_joint_limit_margin_rad):.2f} deg")
    print(f"Est. peak torque         {m.estimated_peak_torque_nm:.3f} N*m | Peak current {m.peak_motor_current_ma} mA")
    print(f"Safety interventions     {m.safety_interventions} | Replans {m.replanning_events}")
    print(f"Saved {csv_p}, {json_p}, {track_fig}, {scene_fig}")
    if not safe_to_release:
        raise SystemExit("FAIL: figure eight did not complete cleanly.")
    print("PASS: physics-aware figure eight completed on hardware.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="Validate plan, dynamics, collision, and safety offline.")
    parser.add_argument("--sim", action="store_true", help="Run full modular figure eight in MuJoCo simulation.")
    parser.add_argument("--port", help="Follower serial port, e.g. COM10.")
    parser.add_argument("--id", help="Calibration ID of the follower arm, e.g. miqi_bot.")
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION_S, help=f"Seconds per loop (default {DEFAULT_DURATION_S:g}).")
    parser.add_argument("--loops", type=int, default=1, help="Number of figure-eight loops.")
    parser.add_argument("--control-hz", type=float, default=CONTROL_HZ, help=f"Streaming loop rate Hz (default {CONTROL_HZ:g}).")
    parser.add_argument("--yes", action="store_true", help="Skip confirmation prompt.")
    parser.add_argument("--p-gain", type=int, default=SERVO_P_GAIN, help=f"Servo P coefficient (default {SERVO_P_GAIN}).")
    parser.add_argument("--servo-acc", type=int, default=SERVO_ACCEL, help=f"STS3215 SRAM Acceleration 0..254 (default {SERVO_ACCEL}).")
    parser.add_argument("--no-correction", action="store_true", help="Disable outer-loop PI correction.")
    parser.add_argument("--no-feedforward", action="store_true", help="Disable gravity/friction compliance feedforward.")
    parser.add_argument("--use-profile-zero", action="store_true", help="Apply zero_deg/sign offsets from compensation JSON.")
    parser.add_argument("--compensation", default=None, help="Optional calibrated compensation JSON path.")
    parser.add_argument("--payload-kg", type=float, default=0.0, help="Configured payload mass [kg].")
    parser.add_argument("--obstacle-sphere", type=float, nargs=4, metavar=("X_MM", "Y_MM", "Z_MM", "R_MM"), default=None,
                        help="Optional virtual sphere obstacle [mm] for collision checking.")
    parser.add_argument("--stay", action="store_true", help="Hold at START_Q with torque enabled instead of returning to rest.")
    args = parser.parse_args()

    if args.duration < 2.5:
        parser.error("Durations below 2.5 s are too fast for hardware.")
    if args.loops < 1:
        parser.error("--loops must be at least 1.")
    if not 8 <= args.p_gain <= 48:
        parser.error("--p-gain must be between 8 and 48.")
    if not 20.0 <= args.control_hz <= 125.0:
        parser.error("--control-hz must be between 20 and 125 Hz.")

    cfg, profile = _configure_system(args)
    dynamics = SO101Dynamics(cfg.dynamics)
    collision = CollisionChecker(cfg.collision)
    if args.obstacle_sphere is not None:
        cx, cy, cz, r = (v / 1000.0 for v in args.obstacle_sphere)
        collision.add_obstacle(SphereObstacle("cli_sphere", (cx, cy, cz), r))

    t_plan0 = time.perf_counter()
    center, traj, residuals = build_figure_eight_trajectory(args.duration, args.loops, dynamics, control_hz=args.control_hz)
    plan_time_s = time.perf_counter() - t_plan0
    peak_speed_deg_s = np.rad2deg(np.max(np.abs(traj.velocities), axis=0))
    peak_tau_nm = np.max(np.abs(traj.estimated_torques), axis=0)

    print(
        f"Figure-eight centre [m] {np.round(center, 4)}, {2000 * HALF_WIDTH_M:.0f} x {2000 * HALF_HEIGHT_M:.0f} mm, "
        f"tilt {np.rad2deg(TILT_RAD):.0f} deg, {args.duration:g} s x {args.loops}, payload {args.payload_kg:g} kg"
    )
    print(f"Max IK residual {residuals.max() * 1000:.3f} mm | Est. peak torque {peak_tau_nm.max():.3f} N*m")
    for j, name in enumerate(JOINT_NAMES):
        q_deg = np.rad2deg(traj.positions[:, j])
        print(f"  {name:<14} [{q_deg.min():7.2f}, {q_deg.max():7.2f}] deg  peak {peak_speed_deg_s[j]:5.1f} deg/s  est_tau {peak_tau_nm[j]:.3f} N*m")

    if args.dry_run:
        val = SafetyManager(cfg.safety, collision_checker=collision, dynamics=dynamics).validate_trajectory(traj)
        print(
            f"Pre-flight safety: safe={val.safe}, min_clearance={val.min_clearance_m*1000:.1f} mm, "
            f"min_joint_margin={np.rad2deg(val.min_joint_margin_rad):.2f} deg, peak_est_torque={val.peak_estimated_torque_nm:.3f} N*m"
        )
        if not val.safe:
            raise SystemExit(f"FAIL: SafetyManager rejected trajectory: {'; '.join(val.reasons)}")
        print("PASS: offline figure-eight trajectory passed dynamics, collision, and safety validation.")
        return

    if args.sim:
        _run_sim(args, cfg, dynamics, collision, profile, center, traj, plan_time_s)
        return

    if not args.port or not args.id:
        parser.error("Physical execution requires --port and --id (or pass --dry-run / --sim).")
    _run_hardware(args, cfg, dynamics, collision, profile, center, traj, plan_time_s)


if __name__ == "__main__":
    main()
