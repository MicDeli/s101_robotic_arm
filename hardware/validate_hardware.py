"""Stage 3 conservative hardware validation for the SO-101 on COM10 / miqi_bot.

Executes stepped low-speed hardware tests in strict order:
1. Read-only 6-servo telemetry without movement.
2. Calibration verification against saved profile & model limits.
3. Conservative quintic transfer from folded rest pose to START_Q + 2 s position hold.
4. Low-speed single-joint move (shoulder_pan +8 deg and return).
5. Gravity compensation calculation check (no unverified raw torque commands).
6. Low-speed Cartesian moves (+25 mm Z, +25 mm X, return) comparing predicted vs actual.
7. Collision-free RRT* move around a virtual sphere obstacle in elevated open space.
8. Slow return to rest pose and clean torque disable.

Outputs:
- results/data/hw_validation_summary.json
- results/data/hw_rrt_trace.csv
- results/figures/hw_rrt_validation.png
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hardware.bus_interface import ARM_LIST, FeetechBusBackend  # noqa: E402
from hardware.motion import transfer_degrees  # noqa: E402
from src.collision import SphereObstacle  # noqa: E402
from src.compensation import CompensationProfile, GravityCompensationFeedforward  # noqa: E402
from src.config import RobotSystemConfig  # noqa: E402
from src.controller import RobotController  # noqa: E402
from src.forward_kinematics import forward_kinematics_pose  # noqa: E402
from src.so101_model import JOINT_LIMITS, JOINT_NAMES, N_JOINTS, START_Q  # noqa: E402
from src.state_estimator import model_radians_to_degrees  # noqa: E402
from tools.visualize_scene import render_scene  # noqa: E402


def _transfer_degrees(
    backend: FeetechBusBackend, start_deg: np.ndarray, goal_deg: np.ndarray, label: str, speed_deg_s: float = 18.0
) -> None:
    """Conservative 50 Hz quintic transfer (handles the folded rest pose)."""
    transfer_degrees(
        backend, start_deg, goal_deg, f"  {label}",
        speed_deg_s=speed_deg_s, control_hz=50.0, min_time_s=2.5, settle_s=0.5, num_retry=2,
    )


def run_validation(port: str, robot_id: str, *, skip_prompt: bool = False) -> dict:
    summary: dict = {"port": port, "robot_id": robot_id}
    backend = FeetechBusBackend(port, robot_id, p_gain=32, i_gain=0, d_gain=32)
    backend.connect()

    try:
        # ---- Step 1: Read-only 6-servo telemetry without movement ----
        snap = backend.read_servo_snapshot()
        tel0 = backend.read_telemetry()
        assert tel0.comm_ok, f"Initial telemetry read failed: {tel0.error_message}"
        rest_deg = np.array([snap[n]["present_pos"] for n in JOINT_NAMES], dtype=float)
        summary["1_readonly_telemetry"] = {
            "passed": True,
            "comm_latency_ms": round(tel0.comm_latency_ms, 2),
            "velocity_supported": backend._velocity_supported,
            "current_supported": backend._current_supported,
            "voltages_v": [snap[n]["voltage_v"] for n in snap],
            "temps_c": [snap[n]["temp_c"] for n in snap],
            "rest_deg": np.round(rest_deg, 2).tolist(),
        }
        print("[1/7] Read-only 6-servo telemetry OK:", summary["1_readonly_telemetry"])

        # ---- Step 2: Calibration verification ----
        cal_deg = backend.calibrated_limits_deg()
        cal_rad = backend.calibrated_limits_rad()
        joint_limits = np.column_stack([
            np.maximum(JOINT_LIMITS[:, 0], cal_rad[:, 0]),
            np.minimum(JOINT_LIMITS[:, 1], cal_rad[:, 1]),
        ])
        assert np.all(joint_limits[:, 0] < joint_limits[:, 1])
        summary["2_calibration_check"] = {
            "passed": True,
            "calibrated_deg": np.round(cal_deg, 1).tolist(),
            "planning_limits_deg": np.round(np.rad2deg(joint_limits), 1).tolist(),
        }
        print("[2/7] Calibration limits verified.")

        if not skip_prompt:
            input("Clear the workspace around the SO-101 arm and press ENTER to begin low-speed motion tests...")

        # Build controller with conservative Stage 3 speed limits.
        cfg = RobotSystemConfig()
        cfg.planner.max_iterations = 800
        cfg.trajectory.max_joint_vel_rad_s = 0.45
        cfg.trajectory.max_joint_acc_rad_s2 = 1.5
        cfg.trajectory.max_joint_jerk_rad_s3 = 10.0
        cfg.trajectory.max_cartesian_vel_m_s = 0.055
        cfg.feedback.kp_outer = 0.25
        cfg.feedback.ki_outer = 1.50
        cfg.feedback.max_correction_rad = float(np.deg2rad(6.0))

        ctrl = RobotController(backend, cfg, joint_limits=joint_limits, realtime=True)

        # ---- Step 3: Approach START_Q safely and test 2.0 s position hold ----
        backend.ensure_torque_enabled()
        start_deg = model_radians_to_degrees(START_Q, backend.zero_deg, backend.sign)
        _transfer_degrees(backend, rest_deg, start_deg, "Approach START_Q", speed_deg_s=18.0)

        res_hold = ctrl.move_joints_direct(START_Q, hold_s=2.0)
        assert res_hold.success and res_hold.metrics is not None, res_hold.message
        summary["3_position_hold"] = {
            "passed": True,
            "hold_error_mm": round(res_hold.metrics.position_holding_error_m * 1000.0, 2),
            "joint_rms_err_deg": round(float(np.rad2deg(res_hold.metrics.joint_rms_error_rad)), 2),
        }
        print("[3/7] Position hold OK:", summary["3_position_hold"])

        # ---- Step 4: Low-speed single-joint movement (shoulder_pan +8 deg & return) ----
        q_pan = START_Q.copy()
        q_pan[0] += np.deg2rad(8.0)
        res_pan = ctrl.move_joints_direct(q_pan, hold_s=0.4)
        assert res_pan.success, res_pan.message
        res_pan_ret = ctrl.move_joints_direct(START_Q, hold_s=0.3)
        assert res_pan_ret.success, res_pan_ret.message
        summary["4_single_joint_move"] = {
            "passed": True,
            "joint_rms_err_deg": round(float(np.rad2deg(res_pan.metrics.joint_rms_error_rad)), 2),
            "cart_rms_err_mm": round(res_pan.metrics.cartesian_rms_error_m * 1000.0, 2),
        }
        print("[4/7] Single-joint move OK:", summary["4_single_joint_move"])

        # ---- Step 5: Gravity compensation calculation check (read-only math, no raw torque write) ----
        profile = CompensationProfile.load(ROOT / "config" / "miqi_bot.compensation.json")
        ff = GravityCompensationFeedforward(ctrl.dynamics, profile, enabled=True)
        g_tau, ff_offset = ff.compute_offset(START_Q, np.zeros(N_JOINTS))
        feas_static = ctrl.dynamics.check_torque_feasibility(START_Q)
        assert feas_static.feasible
        summary["5_gravity_compensation_calc"] = {
            "passed": True,
            "estimated_static_torque_nm": np.round(g_tau, 4).tolist(),
            "bounded_offset_deg": np.round(np.rad2deg(ff_offset), 3).tolist(),
            "peak_utilization_ratio": round(float(np.max(feas_static.utilization_ratio)), 3),
        }
        print("[5/7] Gravity compensation calculation OK:", summary["5_gravity_compensation_calc"])

        # ---- Step 6: Low-speed Cartesian moves (+25 mm Z, +25 mm X, return) ----
        p0, _ = forward_kinematics_pose(START_Q)
        res_cz = ctrl.move_cartesian(p0 + np.array([0.0, 0.0, 0.025]), hold_s=0.4)
        assert res_cz.success, res_cz.message
        res_cx = ctrl.move_cartesian(p0 + np.array([0.025, 0.0, 0.025]), hold_s=0.4)
        assert res_cx.success, res_cx.message
        res_cret = ctrl.move_cartesian(p0, hold_s=0.4)
        assert res_cret.success, res_cret.message
        summary["6_cartesian_moves"] = {
            "passed": True,
            "z_move_cart_rms_mm": round(res_cz.metrics.cartesian_rms_error_m * 1000.0, 2),
            "x_move_cart_rms_mm": round(res_cx.metrics.cartesian_rms_error_m * 1000.0, 2),
            "return_hold_err_mm": round(res_cret.metrics.position_holding_error_m * 1000.0, 2),
        }
        print("[6/7] Cartesian moves OK:", summary["6_cartesian_moves"])

        # ---- Step 7: Collision-free RRT* move around a virtual sphere obstacle ----
        q_rrt_start = np.array([np.deg2rad(20.0), -0.4, 0.6, -0.3, 0.5])
        q_rrt_goal = np.array([np.deg2rad(-18.0), -0.4, 0.6, -0.3, 0.5])
        res_s = ctrl.move_joints_direct(q_rrt_start, hold_s=0.3)
        assert res_s.success, res_s.message

        p_mid, _ = forward_kinematics_pose(0.5 * (q_rrt_start + q_rrt_goal))
        ctrl.collision.add_obstacle(SphereObstacle("virtual_pillar", tuple(p_mid), 0.045))
        res_rrt = ctrl.move_joints_rrt(q_rrt_goal, hold_s=0.5)
        assert res_rrt.success and res_rrt.metrics is not None and res_rrt.trajectory is not None, res_rrt.message

        fig_out = ROOT / "results" / "figures" / "hw_rrt_validation.png"
        csv_out = ROOT / "results" / "data" / "hw_rrt_trace.csv"
        render_scene(
            ctrl.collision,
            q_rrt_goal,
            trajectory=res_rrt.trajectory.positions,
            output_path=fig_out,
            title="Stage 3 Physical Hardware RRT* Avoidance (Virtual Obstacle)",
        )
        ctrl.metrics.save_csv(csv_out)
        ctrl.collision.clear_obstacles()

        summary["7_rrt_virtual_obstacle"] = {
            "passed": True,
            "planning_time_s": round(res_rrt.metrics.planning_time_s, 3),
            "execution_time_s": round(res_rrt.metrics.execution_time_s, 2),
            "joint_rms_err_deg": round(float(np.rad2deg(res_rrt.metrics.joint_rms_error_rad)), 2),
            "cart_rms_err_mm": round(res_rrt.metrics.cartesian_rms_error_m * 1000.0, 2),
            "max_cart_err_mm": round(res_rrt.metrics.max_cartesian_error_m * 1000.0, 2),
            "min_clearance_mm": round(res_rrt.metrics.min_collision_clearance_m * 1000.0, 2),
            "est_peak_torque_nm": round(res_rrt.metrics.estimated_peak_torque_nm, 3),
            "mean_est_latency_ms": round(res_rrt.metrics.mean_estimation_latency_ms, 3),
            "mean_comm_latency_ms": round(res_rrt.metrics.mean_comm_latency_ms, 2),
            "safety_interventions": res_rrt.metrics.safety_interventions,
            "replanning_events": res_rrt.metrics.replanning_events,
            "trace_csv": str(csv_out.relative_to(ROOT)),
            "figure": str(fig_out.relative_to(ROOT)),
        }
        print("[7/7] RRT* hardware validation OK:", summary["7_rrt_virtual_obstacle"])

        out_json = ROOT / "results" / "data" / "hw_validation_summary.json"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary

    finally:
        # Always attempt slow return to folded rest pose before disabling torque.
        try:
            if backend.is_torque_enabled():
                cur_goal = backend.bus.sync_read("Goal_Position", ARM_LIST, normalize=True, num_retry=2)
                cur_goal_deg = np.array([cur_goal[n] for n in JOINT_NAMES], dtype=float)
                _transfer_degrees(backend, cur_goal_deg, rest_deg, "Return to rest", speed_deg_s=18.0)
                backend.disconnect(disable_torque=True)
                print("Returned cleanly to rest pose; torque disabled.")
            else:
                backend.disconnect(disable_torque=False)
        except Exception as exc:  # noqa: BLE001
            print(f"WARNING: return to rest failed ({exc}); leaving torque ENABLED for safety.")
            backend.disconnect(disable_torque=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="COM10")
    parser.add_argument("--id", default="miqi_bot")
    parser.add_argument("--yes", action="store_true", help="Skip confirmation prompt.")
    args = parser.parse_args()
    summary = run_validation(args.port, args.id, skip_prompt=args.yes)
    print("PASS: Stage 3 hardware validation completed.")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
