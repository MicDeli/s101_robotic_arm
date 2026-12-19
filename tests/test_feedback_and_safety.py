"""Unit tests for SupervisoryFeedbackController and centralized SafetyManager."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.so101_model import START_Q  # noqa: E402
from src.collision import CollisionChecker, SphereObstacle  # noqa: E402
from src.config import FeedbackConfig, PayloadConfig, SafetyConfig, TrajectoryConfig  # noqa: E402
from src.dynamics import SO101Dynamics  # noqa: E402
from src.feedback_controller import SupervisoryFeedbackController, TrackingStatus  # noqa: E402
from src.forward_kinematics import forward_kinematics_pose  # noqa: E402
from src.safety import FaultAction, SafetyManager  # noqa: E402
from src.so101_model import N_JOINTS  # noqa: E402
from src.state_estimator import N_SERVOS, RobotState  # noqa: E402


def _make_state(
    t: float,
    q: np.ndarray,
    *,
    load: float = 0.1,
    temp: float = 35.0,
    voltage: float = 7.4,
    current_ma: float | None = 300.0,
    valid: bool = True,
    stale: bool = False,
    failures: int = 0,
) -> RobotState:
    p, r = forward_kinematics_pose(q)
    return RobotState(
        timestamp_s=t,
        q_measured=q.copy(),
        gripper_measured=0.0,
        qd_measured=np.zeros(N_JOINTS),
        load_ratio=np.full(N_SERVOS, load),
        current_ma=None if current_ma is None else np.full(N_SERVOS, current_ma),
        voltage_v=np.full(N_SERVOS, voltage),
        temperature_c=np.full(N_SERVOS, temp),
        q_estimated=q.copy(),
        qd_estimated=np.zeros(N_JOINTS),
        qdd_estimated=np.zeros(N_JOINTS),
        ee_position_m=p,
        ee_rotation=r,
        is_valid=valid,
        is_stale=stale,
        abnormal_flags=() if valid else ("comm_error",),
        consecutive_comm_failures=failures,
        total_comm_failures=failures,
        comm_latency_ms=2.0,
        estimation_latency_ms=0.1,
    )


def test_feedback_distinguishes_all_five_tracking_modes_and_anti_windup():
    fb = SupervisoryFeedbackController(
        FeedbackConfig(
            joint_error_warn_rad=np.deg2rad(3.0),
            joint_error_fault_rad=np.deg2rad(10.0),
            deadband_rad=np.deg2rad(0.3),
            kp_outer=0.4,
            ki_outer=2.0,
            max_correction_rad=np.deg2rad(5.0),
            disturbance_window_s=0.2,
            persistent_loss_s=0.6,
            saturation_load_ratio=0.80,
        )
    )
    q_des = START_Q.copy()

    # 1. NORMAL within deadband -> zero integral creep.
    s_norm = _make_state(0.0, q_des + np.deg2rad(0.1))
    r1 = fb.step(q_des, s_norm)
    assert r1.status == TrackingStatus.NORMAL
    assert np.allclose(r1.integral_offset_rad, 0.0)
    assert np.allclose(r1.command_q, q_des)

    # 2. TEMPORARY_DISTURBANCE (brief 5 deg offset, low load).
    q_dist = q_des.copy()
    q_dist[1] -= np.deg2rad(5.0)
    r2 = fb.step(q_des, _make_state(0.05, q_dist, load=0.3))
    assert r2.status == TrackingStatus.TEMPORARY_DISTURBANCE
    assert not r2.stop_requested

    # 3. MOTOR_SATURATION (elevated error + high PWM load proxy). Integral must freeze (anti-windup).
    i_before = r2.integral_offset_rad.copy()
    r3 = fb.step(q_des, _make_state(0.10, q_dist, load=0.92))
    assert r3.status == TrackingStatus.MOTOR_SATURATION
    assert np.allclose(r3.integral_offset_rad, i_before)

    # 4. PERSISTENT_POSITION_LOSS (large 12 deg error sustained past disturbance_window_s).
    fb.reset()
    q_lost = q_des.copy()
    q_lost[2] -= np.deg2rad(12.0)
    fb.step(q_des, _make_state(1.0, q_lost, load=0.3))
    r4 = fb.step(q_des, _make_state(1.3, q_lost, load=0.3))
    assert r4.status == TrackingStatus.PERSISTENT_POSITION_LOSS
    assert r4.stop_requested and r4.replan_requested

    # 5. COMMUNICATION_FAILURE.
    r5 = fb.step(q_des, _make_state(1.4, q_des, valid=False, stale=True, failures=2))
    assert r5.status == TrackingStatus.COMMUNICATION_FAILURE
    assert r5.stop_requested


def test_safety_manager_fault_responses_and_recovery():
    checker = CollisionChecker()
    dyn = SO101Dynamics()
    safety = SafetyManager(
        SafetyConfig(max_temp_c=60.0, max_current_ma=1500.0, min_clearance_m=0.01),
        collision_checker=checker,
        dynamics=dyn,
    )

    # Comm loss -> HOLD_POSITION (does NOT blindly disable torque).
    dec_comm = safety.check_runtime(_make_state(0.1, START_Q, valid=False, failures=1))
    assert dec_comm.action == FaultAction.HOLD_POSITION
    assert not dec_comm.safe_to_continue
    assert not safety.is_faulted  # temporary comm hold before 3 failures

    # Thermal hazard -> EMERGENCY_DISABLE_TORQUE + fault lockout.
    dec_temp = safety.check_runtime(_make_state(0.2, START_Q, temp=64.0))
    assert dec_temp.action == FaultAction.EMERGENCY_DISABLE_TORQUE
    assert safety.is_faulted

    # Recovery blocked while temperature is still high, succeeds when healthy.
    ok_bad, _ = safety.recover(_make_state(0.3, START_Q, temp=62.0))
    assert not ok_bad
    assert safety.is_faulted

    ok_good, _ = safety.recover(_make_state(0.4, START_Q, temp=38.0))
    assert ok_good
    assert not safety.is_faulted

    # Torque overload during runtime triggers SLOW_DOWN warning when payload exceeds rating.
    dyn.set_payload(PayloadConfig(mass_kg=2.0))
    dec_tau = safety.check_runtime(_make_state(0.5, np.zeros(N_JOINTS)))
    assert dec_tau.action == FaultAction.SLOW_DOWN
    assert safety.intervention_count >= 2
