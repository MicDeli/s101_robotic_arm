"""Unit tests for the 6-servo SO-101 StateEstimator."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import EstimatorConfig  # noqa: E402
from src.forward_kinematics import forward_kinematics_pose  # noqa: E402
from src.so101_model import N_JOINTS  # noqa: E402
from src.state_estimator import (  # noqa: E402
    N_SERVOS,
    RawServoTelemetry,
    StateEstimator,
    degrees_to_model_radians,
    model_radians_to_degrees,
)


def test_degree_radian_mapping_roundtrip():
    q = np.array([0.2, -0.4, 0.6, -0.3, 0.5])
    zero = np.array([-3.7, -3.7, 5.5, 4.3, 0.8])
    sign = np.array([1, 1, 1, 1, 1])
    deg = model_radians_to_degrees(q, zero, sign)
    q_back = degrees_to_model_radians(deg, zero, sign)
    assert np.allclose(q_back, q, atol=1e-12)


def test_alpha_beta_gamma_tracks_sinusoid_velocity_and_acceleration():
    rng = np.random.default_rng(5)
    est = StateEstimator(EstimatorConfig())
    dt = 0.02
    omega = 1.5
    amp = 0.35

    vel_errs, acc_errs = [], []
    for k in range(150):
        t = k * dt
        q_true = amp * np.sin(omega * t) * np.array([1.0, -0.8, 0.6, 0.4, -0.5])
        qd_true = amp * omega * np.cos(omega * t) * np.array([1.0, -0.8, 0.6, 0.4, -0.5])
        qdd_true = -amp * (omega**2) * np.sin(omega * t) * np.array([1.0, -0.8, 0.6, 0.4, -0.5])

        noise = rng.normal(0.0, 0.001, size=N_JOINTS)
        pos_6 = np.append(q_true + noise, 0.1)
        state = est.update(
            RawServoTelemetry(
                timestamp_s=t,
                position_rad=pos_6,
                load_ratio=np.zeros(N_SERVOS),
                voltage_v=np.full(N_SERVOS, 7.4),
                temperature_c=np.full(N_SERVOS, 34.0),
            )
        )
        assert state.is_valid
        # Measured and estimated remain clearly distinct after filtering.
        if k > 25:
            vel_errs.append(np.linalg.norm(state.qd_estimated - qd_true))
            acc_errs.append(np.linalg.norm(state.qdd_estimated - qdd_true))

        p_fk, r_fk = forward_kinematics_pose(state.q_estimated)
        assert np.allclose(state.ee_position_m, p_fk)
        assert np.allclose(state.ee_rotation, r_fk)

    assert np.mean(vel_errs) < 0.15
    assert np.mean(acc_errs) < 0.70


def test_abnormal_jump_stale_and_comm_failure_detection():
    est = StateEstimator(EstimatorConfig(stale_timeout_s=0.1, max_jump_rad=0.3, max_temp_c=60.0))

    # Good initial packet.
    s0 = est.update(RawServoTelemetry(timestamp_s=1.0, position_rad=np.zeros(N_SERVOS)))
    assert s0.is_valid and not s0.is_stale and s0.consecutive_comm_failures == 0

    # Sudden impossible jump rejected.
    jump_pos = np.array([1.2, 0.0, 0.0, 0.0, 0.0, 0.0])
    s1 = est.update(RawServoTelemetry(timestamp_s=1.02, position_rad=jump_pos))
    assert not s1.is_valid
    assert any("abnormal_position_jump" in f for f in s1.abnormal_flags)
    assert s1.consecutive_comm_failures == 1

    # Communication failure increments counter; stale flagged when now_s lags.
    s2 = est.update(RawServoTelemetry(timestamp_s=1.04, position_rad=np.zeros(N_SERVOS), comm_ok=False), now_s=1.5)
    assert not s2.is_valid and s2.is_stale
    assert s2.consecutive_comm_failures == 2

    # Valid recovery packet resets consecutive failures, flags high temp if present.
    s3 = est.update(
        RawServoTelemetry(
            timestamp_s=1.52,
            position_rad=np.zeros(N_SERVOS),
            temperature_c=np.array([35, 62, 35, 35, 35, 35], dtype=float),
            voltage_v=np.full(N_SERVOS, 7.2),
        )
    )
    assert s3.is_valid
    assert s3.consecutive_comm_failures == 0
    assert "high_temperature" in s3.abnormal_flags


def test_multi_second_planning_gap_reseeds_without_extrapolation():
    est = StateEstimator(EstimatorConfig(stale_timeout_s=0.25))
    # Build up non-zero velocity & acceleration during motion.
    for k in range(10):
        t = k * 0.02
        q = np.full(N_SERVOS, 0.2 * (t**2))
        s = est.update(RawServoTelemetry(timestamp_s=t, position_rad=q))
        assert s.is_valid

    # Simulate a 5.5 s pause (e.g. RRT* planning) before a fresh stationary packet arrives.
    q_hold = np.array([0.3, -0.4, 0.5, -0.2, 0.1, 0.0])
    s_after = est.update(RawServoTelemetry(timestamp_s=5.7, position_rad=q_hold))
    assert s_after.is_valid
    assert np.allclose(s_after.q_estimated, q_hold[:N_JOINTS], atol=1e-12)
    assert np.allclose(s_after.qd_estimated, 0.0, atol=1e-12)
    assert np.allclose(s_after.qdd_estimated, 0.0, atol=1e-12)
