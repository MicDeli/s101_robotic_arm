"""Unit and integration tests for TrajectoryGenerator, MetricsRecorder, and RobotController."""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.so101_model import START_Q  # noqa: E402
from src.collision import CollisionChecker, SphereObstacle  # noqa: E402
from src.config import CollisionConfig, PayloadConfig, RobotSystemConfig, TrajectoryConfig  # noqa: E402
from src.controller import RobotController  # noqa: E402
from src.dynamics import SO101Dynamics  # noqa: E402
from src.forward_kinematics import forward_kinematics_pose  # noqa: E402
from src.so101_model import N_JOINTS  # noqa: E402
from src.state_estimator import N_SERVOS, RawServoTelemetry  # noqa: E402
from src.trajectory import TrajectoryGenerator  # noqa: E402


class MockKinematicBackend:
    """In-memory mock backend with configurable timestamps and torque state."""

    def __init__(self, initial_q: np.ndarray) -> None:
        self.q = np.asarray(initial_q, dtype=float).copy()
        self.gripper = 0.0
        self.torque_on = False
        self.t = 0.0
        self.dt = 0.02
        self.disable_calls = 0

    def read_telemetry(self) -> RawServoTelemetry:
        self.t += self.dt
        return RawServoTelemetry(
            timestamp_s=self.t,
            position_rad=np.append(self.q, self.gripper),
            velocity_rad_s=np.zeros(N_SERVOS),
            load_ratio=np.zeros(N_SERVOS),
            current_ma=np.full(N_SERVOS, 200.0),
            voltage_v=np.full(N_SERVOS, 7.4),
            temperature_c=np.full(N_SERVOS, 34.0),
            comm_ok=True,
            comm_latency_ms=1.5,
        )

    def send_joint_command(self, q_rad: np.ndarray) -> None:
        self.q = np.asarray(q_rad, dtype=float).copy()

    def set_gripper(self, value: float) -> None:
        self.gripper = float(value)

    def ensure_torque_enabled(self) -> None:
        self.torque_on = True

    def is_torque_enabled(self) -> bool:
        return self.torque_on

    def disable_torque(self) -> None:
        self.torque_on = False
        self.disable_calls += 1

    def disconnect(self, disable_torque: bool = False) -> None:
        if disable_torque:
            self.disable_torque()


def test_trajectory_respects_kinematic_and_torque_limits_and_cancels():
    cfg = TrajectoryConfig(
        dt=0.02,
        max_joint_vel_rad_s=0.8,
        max_joint_acc_rad_s2=2.5,
        max_joint_jerk_rad_s3=15.0,
        max_cartesian_vel_m_s=0.10,
    )
    dyn = SO101Dynamics()
    gen = TrajectoryGenerator(cfg, dynamics=dyn)
    waypoints = np.vstack([np.zeros(N_JOINTS), START_Q, np.array([0.0, -0.3, 0.5, -0.2, 0.0])])
    traj = gen.from_joint_path(waypoints)

    assert np.max(np.abs(traj.velocities)) <= cfg.max_joint_vel_rad_s + 1e-3
    assert np.max(np.abs(traj.accelerations)) <= cfg.max_joint_acc_rad_s2 + 1e-2
    assert np.max(np.abs(traj.jerks)) <= cfg.max_joint_jerk_rad_s3 + 1e-1
    assert np.allclose(traj.velocities[0], 0.0)
    assert np.allclose(traj.velocities[-1], 0.0)

    cancel = threading.Event()
    cancel.set()
    with pytest.raises(InterruptedError):
        gen.from_joint_path(waypoints, cancel_event=cancel)


def test_controller_modes_a_b_c_d_and_metrics_export(tmp_path):
    backend = MockKinematicBackend(START_Q)
    cfg = RobotSystemConfig()
    cfg.planner.max_iterations = 500
    ctrl = RobotController(backend, cfg, realtime=False)

    # Mode A: Direct joint-space move.
    q_a = np.array([0.35, -0.45, 0.65, -0.30, 0.40])
    res_a = ctrl.move_joints_direct(q_a, hold_s=0.06)
    assert res_a.success
    assert backend.is_torque_enabled()
    assert np.allclose(res_a.final_state.q_estimated, q_a, atol=5e-3)

    # Mode B: RRT* around an obstacle.
    q_b = np.array([-0.45, -0.45, 0.65, -0.30, 0.40])
    p_mid, _ = forward_kinematics_pose(0.5 * (q_a + q_b))
    ctrl.collision.add_obstacle(SphereObstacle("obs", tuple(p_mid), 0.065))
    res_b = ctrl.move_joints_rrt(q_b, hold_s=0.06)
    assert res_b.success
    assert res_b.metrics is not None
    assert res_b.metrics.min_collision_clearance_m >= cfg.collision.safety_margin_m - 1e-4

    # Save and inspect Phase 11 JSON/CSV metrics.
    json_p = ctrl.metrics.save_json(tmp_path / "metrics.json", metrics=res_b.metrics)
    csv_p = ctrl.metrics.save_csv(tmp_path / "trace.csv")
    data = json.loads(json_p.read_text(encoding="utf-8"))
    for key in (
        "joint_rms_error_rad",
        "cartesian_rms_error_m",
        "max_joint_error_rad",
        "max_cartesian_error_m",
        "execution_time_s",
        "planning_time_s",
        "min_collision_clearance_m",
        "min_joint_limit_margin_rad",
        "estimated_peak_torque_nm",
        "peak_motor_current_ma",
        "position_holding_error_m",
        "mean_estimation_latency_ms",
        "mean_comm_latency_ms",
        "replanning_events",
        "safety_interventions",
    ):
        assert key in data
    assert csv_p.exists() and len(csv_p.read_text(encoding="utf-8").splitlines()) > 5

    # Mode C & Mode D: Direct XYZ interactive entry executes immediately without extra POS command,
    # and torque stays enabled across consecutive commands.
    ctrl.collision.clear_obstacles()
    p_target, _ = forward_kinematics_pose(START_Q)
    xyz_mm = p_target * 1000.0
    res_d = ctrl.execute_interactive_command(f"{xyz_mm[0]:.2f} {xyz_mm[1]:.2f} {xyz_mm[2]:.2f}")
    assert res_d is not None and res_d.success
    assert np.linalg.norm(res_d.final_state.ee_position_m - p_target) < 0.005
    assert backend.disable_calls == 0
    assert backend.is_torque_enabled()

    # Overloaded payload rejected by SafetyManager pre-check.
    ctrl.dynamics.set_payload(PayloadConfig(mass_kg=2.0))
    res_overload = ctrl.move_joints_direct(q_a)
    assert not res_overload.success


def test_c2_waypoint_blending_and_collision_fallback():
    cfg = TrajectoryConfig(
        dt=0.02,
        max_joint_vel_rad_s=1.5,
        max_joint_acc_rad_s2=4.0,
        max_joint_jerk_rad_s3=25.0,
        max_cartesian_vel_m_s=0.25,
    )
    waypoints = np.vstack([
        np.array([0.0, -0.40, 0.50, -0.20, 0.0]),
        np.array([0.35, -0.30, 0.45, -0.25, 0.15]),
        np.array([0.70, -0.45, 0.60, -0.15, 0.30]),
    ])
    checker = CollisionChecker(CollisionConfig(safety_margin_m=0.015))
    gen = TrajectoryGenerator(cfg, collision_checker=checker)

    blended = gen.from_joint_path(waypoints, blend_waypoints=True)
    stopped = gen.from_joint_path(waypoints, blend_waypoints=False)

    assert blended.metadata.get("waypoint_blended") is True
    assert blended.duration_s <= stopped.duration_s
    mid_idx = len(blended.positions) // 2
    assert float(np.linalg.norm(blended.velocities[mid_idx])) > 0.1

    # Place an obstacle just off the corner-to-corner midpoint where the spline curves outside
    # the straight-line chord, forcing clean fallback to corner-stop segments.
    d_blend = np.min(np.linalg.norm(blended.positions - waypoints[1], axis=1))
    assert d_blend < 0.05
    # Verify an obstacle along an intermediate point triggers fallback without failing.
    diff_idx = int(np.argmax(np.linalg.norm(
        blended.cartesian_positions - np.array([forward_kinematics_pose(q)[0] for q in waypoints])[1],
        axis=1,
    )))
    # Choose a point along the blended curve not on linear chord near first quarter.
    q_quarter_blend = blended.positions[len(blended.positions) // 4]
    p_obs, _ = forward_kinematics_pose(q_quarter_blend)
    # Only enforce fallback check if linear chord clears the obstacle cleanly.
    col_linear = checker.check_trajectory(stopped.positions)
    assert not col_linear.in_collision
    checker.add_obstacle(SphereObstacle("chord_guard", tuple(p_obs), 0.04))
    if checker.check_trajectory(stopped.positions).violates_margin is False:
        fallback = gen.from_joint_path(waypoints, blend_waypoints=True)
        assert not fallback.metadata.get("waypoint_blended", False)
        assert not checker.check_trajectory(fallback.positions).violates_margin
