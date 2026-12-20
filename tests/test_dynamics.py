"""Unit tests for STS3215 specs, SO-101 rigid-body dynamics, payload, and compensation."""
from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.compensation import CompensationProfile, GravityCompensationFeedforward  # noqa: E402
from src.config import DynamicsConfig, PayloadConfig, RobotSystemConfig  # noqa: E402
from src.dynamics import SO101Dynamics  # noqa: E402
from src.forward_kinematics import forward_kinematics  # noqa: E402
from src.jacobian import geometric_jacobian  # noqa: E402
from src.so101_model import JOINT_LIMITS, N_JOINTS  # noqa: E402
from src.sts3215 import STS3215Spec  # noqa: E402

RNG = np.random.default_rng(12)


def test_sts3215_voltage_interpolation_and_envelope():
    spec_6v = STS3215Spec(6.0)
    spec_74v = STS3215Spec(7.4)
    assert spec_74v.stall_torque_nm > spec_6v.stall_torque_nm
    assert spec_74v.no_load_speed_rad_s > spec_6v.no_load_speed_rad_s
    assert np.isclose(spec_74v.available_torque(0.0), spec_74v.stall_torque_nm)
    assert np.isclose(spec_74v.available_torque(spec_74v.no_load_speed_rad_s), 0.0)
    assert np.isclose(spec_74v.available_torque(100.0), 0.0)
    with pytest.raises(ValueError):
        STS3215Spec(5.0)


def test_mass_matrix_symmetric_and_positive_definite():
    dyn = SO101Dynamics()
    for _ in range(25):
        q = RNG.uniform(JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
        m = dyn.mass_matrix(q)
        assert m.shape == (N_JOINTS, N_JOINTS)
        assert np.allclose(m, m.T, atol=1e-12)
        eigvals = np.linalg.eigvalsh(m)
        assert np.all(eigvals > 0.0)


def test_inverse_dynamics_matches_mujoco_rne_with_armature():
    dyn = SO101Dynamics()
    for _ in range(20):
        q = RNG.uniform(JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
        qd = RNG.uniform(-1.5, 1.5, size=N_JOINTS)
        qdd = RNG.uniform(-5.0, 5.0, size=N_JOINTS)

        bd = dyn.inverse_dynamics(q, qd, qdd, include_friction=False)

        dyn.data.qpos[:] = 0.0
        dyn.data.qvel[:] = 0.0
        dyn.data.qacc[:] = 0.0
        dyn.data.qpos[dyn._qadr] = q
        dyn.data.qvel[dyn._dadr] = qd
        dyn.data.qacc[dyn._dadr] = qdd
        mujoco.mj_fwdPosition(dyn.model, dyn.data)
        mujoco.mj_fwdVelocity(dyn.model, dyn.data)
        tau_rne = np.empty(dyn.model.nv)
        mujoco.mj_rne(dyn.model, dyn.data, 1, tau_rne)
        expected = tau_rne[dyn._dadr] + dyn._armature * qdd

        assert np.allclose(bd.total_nm, expected, atol=1e-9)
        assert np.allclose(bd.gravity_nm, dyn.static_holding_torque(q), atol=1e-12)


def test_shoulder_pan_has_zero_gravity_torque():
    dyn = SO101Dynamics()
    for _ in range(20):
        q = RNG.uniform(JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
        g = dyn.gravity_torque(q)
        assert abs(g[0]) < 1e-10


def test_payload_gravity_matches_jacobian_transpose():
    dyn_empty = SO101Dynamics()
    payload = PayloadConfig(mass_kg=0.25, com_local_m=(0.01, -0.02, 0.03), inertia_diag_kg_m2=(1e-4, 1e-4, 1e-4))
    dyn_loaded = SO101Dynamics(DynamicsConfig(payload=payload))

    for _ in range(15):
        q = RNG.uniform(JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
        g0 = dyn_empty.gravity_torque(q)
        g1 = dyn_loaded.gravity_torque(q)

        # World gravity force on payload at local offset in gripper_frame_link:
        # tau_payload = J_point(q)^T * (-m * g_world) because RNE computes torque needed to oppose gravity.
        T_ee = forward_kinematics(q)
        r_offset_world = T_ee[:3, :3] @ np.asarray(payload.com_local_m)
        J_ee = geometric_jacobian(q)
        # Linear velocity of offset point = v_ee + w x r_offset = (J_v - [r_offset]_x J_w) qd
        J_p = J_ee[:3] - np.cross(r_offset_world, J_ee[3:].T).T
        f_gravity = np.array([0.0, 0.0, -9.81 * payload.mass_kg])
        expected_delta = -J_p.T @ f_gravity
        assert np.allclose(g1 - g0, expected_delta, atol=1e-6)


def test_friction_and_torque_feasibility():
    dyn = SO101Dynamics()
    f_pos = dyn.friction_torque(np.ones(N_JOINTS))
    f_neg = dyn.friction_torque(-np.ones(N_JOINTS))
    assert np.all(f_pos > 0.0)
    assert np.allclose(f_pos, -f_neg)

    # Nominal horizontal pose with zero payload should be feasible.
    res_ok = dyn.check_torque_feasibility(np.zeros(N_JOINTS))
    assert res_ok.feasible
    assert len(res_ok.violating_joints) == 0

    # Excessive payload should fail torque feasibility on shoulder_lift.
    dyn.set_payload(PayloadConfig(mass_kg=2.5))
    res_heavy = dyn.check_torque_feasibility(np.zeros(N_JOINTS))
    assert not res_heavy.feasible
    assert "shoulder_lift" in res_heavy.violating_joints

    # Telemetry snapshot includes payload & calibration flags.
    tel = dyn.telemetry(np.zeros(N_JOINTS))
    assert tel.payload_mass_kg == pytest.approx(2.5)
    assert tel.friction_calibrated is False


def test_compensation_profile_and_config_roundtrip(tmp_path):
    profile_path = ROOT / "config" / "miqi_bot.compensation.json"
    profile = CompensationProfile.load(profile_path)
    dyn = SO101Dynamics()
    ff = GravityCompensationFeedforward(dyn, profile, enabled=True)
    g_tau, offset = ff.compute_offset(np.zeros(N_JOINTS), np.zeros(N_JOINTS))
    assert np.all(np.abs(offset) <= profile.offset_limits + 1e-12)
    assert abs(g_tau[1]) > 0.05

    cfg = RobotSystemConfig()
    cfg_path = tmp_path / "sys_cfg.json"
    cfg.save(cfg_path)
    loaded = RobotSystemConfig.load(cfg_path)
    assert loaded.dynamics.motor_voltage_v == pytest.approx(cfg.dynamics.motor_voltage_v)
    assert loaded.planner.seed == cfg.planner.seed


def test_single_rne_total_torque_matches_inverse_dynamics():
    payload = PayloadConfig(mass_kg=0.15, com_local_m=(0.01, -0.01, 0.02), inertia_diag_kg_m2=(1e-4, 1e-4, 1e-4))
    for cfg in (DynamicsConfig(), DynamicsConfig(payload=payload)):
        dyn = SO101Dynamics(cfg)
        for _ in range(15):
            q = RNG.uniform(JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
            qd = RNG.uniform(-2.0, 2.0, size=N_JOINTS)
            qdd = RNG.uniform(-5.0, 5.0, size=N_JOINTS)
            for include_friction in (False, True):
                ref = dyn.inverse_dynamics(q, qd, qdd, include_friction=include_friction).total_nm
                fast = dyn.total_torque(q, qd, qdd, include_friction=include_friction)
                assert np.allclose(fast, ref, atol=1e-12)
                f_ref = dyn.check_torque_feasibility_from_torque(ref, qd)
                f_fast = dyn.check_torque_feasibility(q, qd, qdd, include_friction=include_friction)
                assert f_fast.feasible == f_ref.feasible
                assert np.allclose(f_fast.estimated_torque_nm, f_ref.estimated_torque_nm, atol=1e-12)
