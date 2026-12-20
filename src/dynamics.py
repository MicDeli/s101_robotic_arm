"""Rigid-body manipulator dynamics and torque feasibility for the SO-101 arm.

Implements the standard manipulator equation in SI units (N*m, rad, s):

    M(q) qdd + C(q, qd) qd + G(q) + F(qd) = tau

using a private MuJoCo rigid-body model derived from ``models/so101/scene.xml``
for inertial, Coriolis/centrifugal, and gravitational terms, combined with a
parameterized Coulomb + viscous friction model and configurable end-effector
payload mass, CoM, and inertia.

NOTE:
- Computed torques are **model-based estimates**, NOT measured motor torques.
- Nominal friction parameters in ``so101_new_calib.xml`` are uncalibrated unless
  explicitly calibrated and marked in ``FrictionConfig.calibrated``.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .config import DynamicsConfig, PayloadConfig
from .so101_model import JOINT_NAMES, N_JOINTS
from .sts3215 import STS3215Spec

# Fixed transform from MuJoCo 'gripper' body frame to URDF 'gripper_frame_link'.
_P_EE_IN_GRIPPER = np.array([-0.0079, -0.000218121, -0.0981274], dtype=float)
_R_EE_IN_GRIPPER = np.diag([-1.0, 1.0, -1.0])


@dataclass(frozen=True)
class DynamicsBreakdown:
    """Decomposed terms of M(q)qdd + C(q,qd)qd + G(q) + F(qd) = tau [N*m]."""

    inertial_nm: np.ndarray
    coriolis_nm: np.ndarray
    gravity_nm: np.ndarray
    friction_nm: np.ndarray
    total_nm: np.ndarray


@dataclass(frozen=True)
class TorqueFeasibilityResult:
    """Torque feasibility check against STS3215 voltage-rated actuator limits."""

    feasible: bool
    estimated_torque_nm: np.ndarray
    available_torque_nm: np.ndarray
    safe_limit_nm: np.ndarray
    utilization_ratio: np.ndarray
    margin_nm: np.ndarray
    violating_joints: tuple[str, ...]
    exceeds_rated_continuous: tuple[str, ...]


@dataclass(frozen=True)
class TorqueTelemetry:
    """Structured torque-demand telemetry snapshot (estimated, not measured)."""

    q_rad: np.ndarray
    qd_rad_s: np.ndarray
    qdd_rad_s2: np.ndarray
    breakdown: DynamicsBreakdown
    feasibility: TorqueFeasibilityResult
    payload_mass_kg: float
    friction_calibrated: bool


def _skew_sq(d: np.ndarray) -> np.ndarray:
    """Parallel-axis shift matrix (||d||^2 I - d d^T) for inertia shifting."""
    return float(d @ d) * np.eye(3) - np.outer(d, d)


class SO101Dynamics:
    """Rigid-body dynamics engine for the 5-DoF SO-101 manipulator."""

    def __init__(self, config: DynamicsConfig | None = None) -> None:
        self.config = config or DynamicsConfig()
        self.motor = STS3215Spec(self.config.motor_voltage_v)
        self.model = mujoco.MjModel.from_xml_path(self.config.scene_path)
        self.model.opt.gravity[:] = self.config.gravity_m_s2
        self.data = mujoco.MjData(self.model)

        jnt_ids = [self.model.joint(name).id for name in JOINT_NAMES]
        self._qadr = np.array(self.model.jnt_qposadr[jnt_ids], dtype=int)
        self._dadr = np.array(self.model.jnt_dofadr[jnt_ids], dtype=int)
        self._armature = self.model.dof_armature[self._dadr].copy()
        self._tau_buf = np.empty(self.model.nv, dtype=float)
        self._full_m_buf = np.zeros((self.model.nv, self.model.nv), dtype=float)

        # Save unloaded gripper inertial properties to allow exact payload updates.
        self._gripper_body_id = self.model.body("gripper").id
        self._base_mass = float(self.model.body_mass[self._gripper_body_id])
        self._base_ipos = self.model.body_ipos[self._gripper_body_id].copy()
        self._base_inertia = self.model.body_inertia[self._gripper_body_id].copy()
        self._base_iquat = self.model.body_iquat[self._gripper_body_id].copy()

        # Precompute unloaded inertia tensor in the gripper body frame.
        r0 = Rotation.from_quat(
            [self._base_iquat[1], self._base_iquat[2], self._base_iquat[3], self._base_iquat[0]]
        ).as_matrix()
        self._base_inertia_tensor = r0 @ np.diag(self._base_inertia) @ r0.T

        self._payload = PayloadConfig()
        self.set_payload(self.config.payload)

    @property
    def payload(self) -> PayloadConfig:
        return self._payload

    def set_payload(self, payload: PayloadConfig) -> None:
        """Attach or update a rigid payload on ``gripper_frame_link``."""
        self._payload = payload
        bid = self._gripper_body_id
        if payload.mass_kg == 0.0:
            self.model.body_mass[bid] = self._base_mass
            self.model.body_ipos[bid] = self._base_ipos
            self.model.body_inertia[bid] = self._base_inertia
            self.model.body_iquat[bid] = self._base_iquat
            mujoco.mj_setConst(self.model, self.data)
            return

        m0 = self._base_mass
        c0 = self._base_ipos
        mp = payload.mass_kg
        cp = _P_EE_IN_GRIPPER + _R_EE_IN_GRIPPER @ np.asarray(payload.com_local_m, dtype=float)
        ip = _R_EE_IN_GRIPPER @ np.diag(payload.inertia_diag_kg_m2) @ _R_EE_IN_GRIPPER.T

        m_tot = m0 + mp
        c_tot = (m0 * c0 + mp * cp) / m_tot
        i_tot = (
            self._base_inertia_tensor
            + m0 * _skew_sq(c0 - c_tot)
            + ip
            + mp * _skew_sq(cp - c_tot)
        )
        evals, evecs = np.linalg.eigh(0.5 * (i_tot + i_tot.T))
        evals = np.maximum(evals, 1e-12)
        if np.linalg.det(evecs) < 0.0:
            evecs[:, 2] *= -1.0
        q_xyzw = Rotation.from_matrix(evecs).as_quat()

        self.model.body_mass[bid] = m_tot
        self.model.body_ipos[bid] = c_tot
        self.model.body_inertia[bid] = evals
        self.model.body_iquat[bid] = [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]]
        mujoco.mj_setConst(self.model, self.data)

    @staticmethod
    def _validate_vec(vec: np.ndarray | None, name: str, default_zero: bool = False) -> np.ndarray:
        if vec is None:
            if default_zero:
                return np.zeros(N_JOINTS, dtype=float)
            raise ValueError(f"{name} must not be None.")
        arr = np.asarray(vec, dtype=float).reshape(-1)
        if arr.shape != (N_JOINTS,) or not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must have {N_JOINTS} finite values.")
        return arr

    def _set_state(
        self, q: np.ndarray, qd: np.ndarray | None = None, qdd: np.ndarray | None = None
    ) -> None:
        self.data.qpos[:] = 0.0
        self.data.qvel[:] = 0.0
        self.data.qacc[:] = 0.0
        self.data.qpos[self._qadr] = q
        if qd is not None:
            self.data.qvel[self._dadr] = qd
        if qdd is not None:
            self.data.qacc[self._dadr] = qdd

    def mass_matrix(self, q: np.ndarray) -> np.ndarray:
        """Compute the 5x5 symmetric positive-definite joint-space inertia matrix M(q)."""
        q_arr = self._validate_vec(q, "q")
        self._set_state(q_arr)
        mujoco.mj_fwdPosition(self.model, self.data)
        mujoco.mj_crb(self.model, self.data)
        full_m = np.zeros((self.model.nv, self.model.nv), dtype=float)
        mujoco.mj_fullM(self.model, full_m, self.data.qM)
        m = full_m[np.ix_(self._dadr, self._dadr)]
        return 0.5 * (m + m.T)

    def gravity_torque(self, q: np.ndarray) -> np.ndarray:
        """Compute static gravity torque G(q) [N*m] required to hold configuration q."""
        q_arr = self._validate_vec(q, "q")
        self._set_state(q_arr)
        mujoco.mj_fwdPosition(self.model, self.data)
        mujoco.mj_fwdVelocity(self.model, self.data)
        tau = np.empty(self.model.nv, dtype=float)
        mujoco.mj_rne(self.model, self.data, 0, tau)
        return tau[self._dadr].copy()

    def static_holding_torque(self, q: np.ndarray) -> np.ndarray:
        """Estimate torque required to hold stationary configuration q [N*m]."""
        return self.gravity_torque(q)

    def coriolis_centrifugal(self, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
        """Compute Coriolis and centrifugal torque vector C(q, qd) * qd [N*m]."""
        q_arr = self._validate_vec(q, "q")
        qd_arr = self._validate_vec(qd, "qd")
        g = self.gravity_torque(q_arr)
        self._set_state(q_arr, qd_arr)
        mujoco.mj_fwdPosition(self.model, self.data)
        mujoco.mj_fwdVelocity(self.model, self.data)
        tau = np.empty(self.model.nv, dtype=float)
        mujoco.mj_rne(self.model, self.data, 1, tau)
        return tau[self._dadr].copy() - g

    def friction_torque(self, qd: np.ndarray) -> np.ndarray:
        """Compute parameterized Coulomb + viscous joint friction F(qd) [N*m]."""
        qd_arr = self._validate_vec(qd, "qd")
        coulomb = np.asarray(self.config.friction.coulomb_nm, dtype=float)
        viscous = np.asarray(self.config.friction.viscous_nms_rad, dtype=float)
        v_trans = self.config.friction.velocity_transition_rad_s
        return coulomb * np.tanh(qd_arr / v_trans) + viscous * qd_arr

    def _rne_rigid_torque(self, q_arr: np.ndarray, qd_arr: np.ndarray, qdd_arr: np.ndarray) -> np.ndarray:
        """Compute M(q)qdd + C(q,qd)qd + G(q) in a single MuJoCo RNE pass."""
        self._set_state(q_arr, qd_arr, qdd_arr)
        mujoco.mj_fwdPosition(self.model, self.data)
        mujoco.mj_fwdVelocity(self.model, self.data)
        mujoco.mj_rne(self.model, self.data, 1, self._tau_buf)
        return self._tau_buf[self._dadr].copy() + self._armature * qdd_arr

    def total_torque(
        self,
        q: np.ndarray,
        qd: np.ndarray | None = None,
        qdd: np.ndarray | None = None,
        *,
        include_friction: bool = True,
    ) -> np.ndarray:
        """Fast total joint torque M(q)qdd + C(q,qd)qd + G(q) [+ F(qd)] via single RNE."""
        q_arr = self._validate_vec(q, "q")
        qd_arr = self._validate_vec(qd, "qd", default_zero=True)
        qdd_arr = self._validate_vec(qdd, "qdd", default_zero=True)
        total = self._rne_rigid_torque(q_arr, qd_arr, qdd_arr)
        if include_friction:
            total = total + self.friction_torque(qd_arr)
        return total

    def inverse_dynamics(
        self,
        q: np.ndarray,
        qd: np.ndarray | None = None,
        qdd: np.ndarray | None = None,
        *,
        include_friction: bool = True,
    ) -> DynamicsBreakdown:
        """Evaluate M(q) qdd + C(q, qd) qd + G(q) + F(qd) with a single mj_fwdPosition."""
        q_arr = self._validate_vec(q, "q")
        qd_arr = self._validate_vec(qd, "qd", default_zero=True)
        qdd_arr = self._validate_vec(qdd, "qdd", default_zero=True)

        # Single position pass shared by CRB inertia, gravity, and Coriolis RNE calls.
        self._set_state(q_arr)
        mujoco.mj_fwdPosition(self.model, self.data)
        mujoco.mj_crb(self.model, self.data)
        self._full_m_buf.fill(0.0)
        mujoco.mj_fullM(self.model, self._full_m_buf, self.data.qM)
        m = self._full_m_buf[np.ix_(self._dadr, self._dadr)]
        m = 0.5 * (m + m.T)
        inertial = m @ qdd_arr

        # Gravity term (qvel = 0, qacc = 0).
        mujoco.mj_fwdVelocity(self.model, self.data)
        mujoco.mj_rne(self.model, self.data, 0, self._tau_buf)
        gravity = self._tau_buf[self._dadr].copy()

        # Coriolis/centrifugal term (qvel = qd, qacc = 0).
        self.data.qvel[self._dadr] = qd_arr
        mujoco.mj_fwdVelocity(self.model, self.data)
        mujoco.mj_rne(self.model, self.data, 1, self._tau_buf)
        coriolis = self._tau_buf[self._dadr].copy() - gravity

        friction = self.friction_torque(qd_arr) if include_friction else np.zeros(N_JOINTS, dtype=float)
        total = inertial + coriolis + gravity + friction
        return DynamicsBreakdown(
            inertial_nm=inertial,
            coriolis_nm=coriolis,
            gravity_nm=gravity,
            friction_nm=friction,
            total_nm=total,
        )

    def check_torque_feasibility_from_torque(
        self, total_nm: np.ndarray, qd: np.ndarray | None = None
    ) -> TorqueFeasibilityResult:
        """Check precomputed total torque demand against safe STS3215 motor bounds."""
        qd_arr = self._validate_vec(qd, "qd", default_zero=True)
        tau = np.asarray(total_nm, dtype=float)
        avail = self.motor.available_torque(qd_arr)
        safe_limit = self.config.torque_safety_factor * avail
        abs_tau = np.abs(tau)

        with np.errstate(divide="ignore", invalid="ignore"):
            utilization = np.where(safe_limit > 1e-9, abs_tau / safe_limit, np.inf)
        margin = safe_limit - abs_tau
        violating = tuple(
            name for name, viol in zip(JOINT_NAMES, abs_tau > safe_limit) if viol
        )
        exceeds_rated = tuple(
            name
            for name, over in zip(JOINT_NAMES, abs_tau > self.motor.rated_torque_nm)
            if over
        )
        return TorqueFeasibilityResult(
            feasible=len(violating) == 0,
            estimated_torque_nm=tau,
            available_torque_nm=avail,
            safe_limit_nm=safe_limit,
            utilization_ratio=utilization,
            margin_nm=margin,
            violating_joints=violating,
            exceeds_rated_continuous=exceeds_rated,
        )

    def check_torque_feasibility(
        self,
        q: np.ndarray,
        qd: np.ndarray | None = None,
        qdd: np.ndarray | None = None,
        *,
        include_friction: bool = True,
    ) -> TorqueFeasibilityResult:
        """Check whether estimated torque demand fits inside safe STS3215 motor bounds."""
        qd_arr = self._validate_vec(qd, "qd", default_zero=True)
        total = self.total_torque(q, qd_arr, qdd, include_friction=include_friction)
        return self.check_torque_feasibility_from_torque(total, qd_arr)

    def telemetry(
        self,
        q: np.ndarray,
        qd: np.ndarray | None = None,
        qdd: np.ndarray | None = None,
    ) -> TorqueTelemetry:
        """Build structured torque-demand telemetry for logging or supervisory checks."""
        q_arr = self._validate_vec(q, "q")
        qd_arr = self._validate_vec(qd, "qd", default_zero=True)
        qdd_arr = self._validate_vec(qdd, "qdd", default_zero=True)
        breakdown = self.inverse_dynamics(q_arr, qd_arr, qdd_arr)
        feasibility = self.check_torque_feasibility_from_torque(breakdown.total_nm, qd_arr)
        return TorqueTelemetry(
            q_rad=q_arr,
            qd_rad_s=qd_arr,
            qdd_rad_s2=qdd_arr,
            breakdown=breakdown,
            feasibility=feasibility,
            payload_mass_kg=self._payload.mass_kg,
            friction_calibrated=self.config.friction.calibrated,
        )
