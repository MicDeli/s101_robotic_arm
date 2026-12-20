"""Bounded, torque-feasible trajectories in the SO-101 joint space.

``quintic_blend``, ``figure_eight``, and ``interpolate_joint_path`` live in
``src.motion_profiles`` and are re-exported here for backward compatibility.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy.interpolate import CubicSpline

from .collision import CollisionChecker
from .config import TrajectoryConfig
from .dynamics import SO101Dynamics
from .forward_kinematics import forward_kinematics_pose, forward_kinematics_positions
from .inverse_kinematics import inverse_kinematics
from .motion_profiles import (
    figure_eight,
    interpolate_joint_path,
    quintic_blend,
    quintic_derivatives,
)
from .so101_model import JOINT_LIMITS, N_JOINTS
from .spline_timing import time_scale_spline, try_blended_spline_path

__all__ = ["Trajectory", "TrajectoryGenerator", "figure_eight", "interpolate_joint_path", "quintic_blend"]


@dataclass(frozen=True)
class Trajectory:
    """Time-parameterized executable robot trajectory."""

    times: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    accelerations: np.ndarray
    jerks: np.ndarray
    dt: float
    cartesian_positions: np.ndarray
    estimated_torques: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return float(self.times[-1]) if len(self.times) else 0.0

    def sample(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Interpolate (q, qd, qdd) at time ``t`` [s]."""
        tc = float(np.clip(t, 0.0, self.duration_s))
        q = np.array([np.interp(tc, self.times, self.positions[:, j]) for j in range(N_JOINTS)])
        qd = np.array([np.interp(tc, self.times, self.velocities[:, j]) for j in range(N_JOINTS)])
        qdd = np.array([np.interp(tc, self.times, self.accelerations[:, j]) for j in range(N_JOINTS)])
        return q, qd, qdd


class TrajectoryGenerator:
    """Converts joint or Cartesian paths into bounded, torque-feasible trajectories."""

    def __init__(
        self,
        config: TrajectoryConfig | None = None,
        *,
        dynamics: SO101Dynamics | None = None,
        collision_checker: CollisionChecker | None = None,
        joint_limits: np.ndarray | None = None,
    ) -> None:
        self.config = config or TrajectoryConfig()
        self.dynamics = dynamics
        self.collision = collision_checker
        self.joint_limits = (
            JOINT_LIMITS.copy() if joint_limits is None else np.asarray(joint_limits, dtype=float)
        )

    def _within_joint_bounds(self, q_mat: np.ndarray) -> bool:
        return not (
            np.any(q_mat < self.joint_limits[:, 0] - 1e-6)
            or np.any(q_mat > self.joint_limits[:, 1] + 1e-6)
        )

    def _validate_joint_bounds(self, q_mat: np.ndarray) -> None:
        if not self._within_joint_bounds(q_mat):
            raise ValueError("Trajectory waypoints exceed configured joint position limits.")

    def _scaled_limits(self, speed_scale: float) -> tuple[float, float, float, float]:
        c = self.config
        s_dyn = min(1.0, speed_scale)
        return (
            c.max_joint_vel_rad_s * speed_scale,
            c.max_joint_acc_rad_s2 * s_dyn,
            c.max_joint_jerk_rad_s3 * s_dyn,
            c.max_cartesian_vel_m_s * speed_scale,
        )

    def _check_torques(self, q: np.ndarray, qd: np.ndarray, qdd: np.ndarray) -> tuple[bool, np.ndarray]:
        if self.dynamics is None:
            return True, np.zeros_like(q)
        taus = np.empty_like(q)
        feasible = True
        for i in range(len(q)):
            res = self.dynamics.check_torque_feasibility(q[i], qd[i], qdd[i])
            taus[i] = res.estimated_torque_nm
            if not res.feasible:
                feasible = False
        return feasible, taus

    def _static_torques_ok(self, q: np.ndarray) -> bool:
        if self.dynamics is None:
            return True
        return all(self.dynamics.check_torque_feasibility(qi).feasible for qi in q[:: max(1, len(q) // 10)])

    def from_joint_path(
        self,
        waypoints: Sequence[np.ndarray] | np.ndarray,
        *,
        speed_scale: float = 1.0,
        blend_waypoints: bool = True,
        cancel_event: threading.Event | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Trajectory:
        """Build a smooth trajectory through joint-space waypoints (C2 spline blend when valid)."""
        pts = np.asarray(waypoints, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != N_JOINTS or len(pts) < 2 or not np.all(np.isfinite(pts)):
            raise ValueError(f"Expected finite waypoints of shape (M, {N_JOINTS}) with M >= 2.")
        self._validate_joint_bounds(pts)
        if speed_scale <= 0.0 or not np.isfinite(speed_scale):
            raise ValueError("speed_scale must be positive.")
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Trajectory generation cancelled.")

        limits = self._scaled_limits(speed_scale)
        if blend_waypoints and len(pts) > 2:
            blended = try_blended_spline_path(self, pts, limits, cancel_event, metadata)
            if blended is not None:
                return blended

        dt = self.config.dt
        v_lim, a_lim, j_lim, ee_lim = limits
        all_q, all_qd = [pts[0].copy()], [np.zeros(N_JOINTS, dtype=float)]
        all_qdd, all_qddd = [np.zeros(N_JOINTS, dtype=float)], [np.zeros(N_JOINTS, dtype=float)]
        all_tau = [self.dynamics.gravity_torque(pts[0]) if self.dynamics else np.zeros(N_JOINTS)]
        all_cart = [forward_kinematics_pose(pts[0])[0]]

        for seg_idx, (qa, qb) in enumerate(zip(pts[:-1], pts[1:])):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Trajectory generation cancelled.")
            delta = qb - qa
            max_d = float(np.max(np.abs(delta)))
            if max_d < 1e-7:
                continue
            dur = max(dt, 1.875 * max_d / v_lim, np.sqrt(5.7735027 * max_d / a_lim), np.cbrt(60.0 * max_d / j_lim))
            for attempt in range(6):
                steps = max(2, int(np.ceil(dur / dt)))
                dur_step = steps * dt
                s, ds, dds, ddds = quintic_derivatives(np.linspace(0.0, 1.0, steps + 1))
                q = qa[None, :] + s[:, None] * delta[None, :]
                qd = (ds[:, None] / dur_step) * delta[None, :]
                qdd = (dds[:, None] / dur_step**2) * delta[None, :]
                qddd = (ddds[:, None] / dur_step**3) * delta[None, :]

                cart = forward_kinematics_positions(q)
                ee_speeds = np.linalg.norm(np.diff(cart, axis=0), axis=1) / dt
                peak_ee = float(np.max(ee_speeds)) if len(ee_speeds) else 0.0
                if peak_ee > ee_lim * 1.02:
                    dur = max(dur * (peak_ee / ee_lim), dur_step + dt)
                    continue
                feas_ok, taus = self._check_torques(q, qd, qdd)
                if not feas_ok:
                    if not self._static_torques_ok(q):
                        raise ValueError(f"Segment {seg_idx} violates static motor torque limits.")
                    if attempt < 5:
                        dur *= 1.35
                        continue
                    raise ValueError(f"Segment {seg_idx} violates dynamic motor torque limits.")
                break
            all_q.extend(q[1:])
            all_qd.extend(qd[1:])
            all_qdd.extend(qdd[1:])
            all_qddd.extend(qddd[1:])
            all_tau.extend(taus[1:])
            all_cart.extend(cart[1:])

        q_arr = np.asarray(all_q, dtype=float)
        if self.collision is not None:
            col_rep = self.collision.check_trajectory(q_arr)
            if col_rep.in_collision or col_rep.violates_margin:
                raise ValueError(
                    f"Trajectory failed collision check: {col_rep.closest_pair} "
                    f"(clearance {col_rep.min_clearance_m * 1000:.1f} mm)."
                )
        return Trajectory(
            times=np.arange(len(q_arr), dtype=float) * dt,
            positions=q_arr,
            velocities=np.asarray(all_qd, dtype=float),
            accelerations=np.asarray(all_qdd, dtype=float),
            jerks=np.asarray(all_qddd, dtype=float),
            dt=dt,
            cartesian_positions=np.asarray(all_cart, dtype=float),
            estimated_torques=np.asarray(all_tau, dtype=float),
            metadata=dict(metadata or {}),
        )

    def from_cartesian_waypoints(
        self,
        waypoints_xyz: Sequence[np.ndarray] | np.ndarray,
        start_q: np.ndarray,
        *,
        position_tol: float = 1e-4,
        max_joint_step: float = 0.25,
        speed_scale: float = 1.0,
        cancel_event: threading.Event | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Trajectory:
        """Solve continuous IK along Cartesian waypoints and produce a bounded smooth trajectory."""
        targets = np.asarray(waypoints_xyz, dtype=float)
        if targets.ndim != 2 or targets.shape[1] != 3 or len(targets) == 0:
            raise ValueError("Expected Cartesian waypoints of shape (K, 3).")
        q0 = np.asarray(start_q, dtype=float).reshape(-1)
        self._validate_joint_bounds(q0[None, :])

        prev_p = forward_kinematics_pose(q0)[0]
        dense_xyz: list[np.ndarray] = []
        for pt in targets:
            dist = float(np.linalg.norm(pt - prev_p))
            n_sub = max(2 if dist > 1e-3 else 1, int(np.ceil(dist / 0.008)))
            dense_xyz.extend(prev_p + float(s) * (pt - prev_p) for s in np.linspace(0.0, 1.0, n_sub + 1)[1:])
            prev_p = pt

        knots = [q0.copy()]
        for idx, pt in enumerate(dense_xyz, start=1):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Trajectory generation cancelled.")
            sol = inverse_kinematics(pt, knots[-1], position_tol=position_tol, joint_limits=self.joint_limits)
            if not sol.converged:
                raise ValueError(
                    f"Cartesian IK failed at step {idx}/{len(dense_xyz)} (residual {sol.position_error*1000:.2f} mm)."
                )
            if np.any(sol.q < self.joint_limits[:, 0]) or np.any(sol.q > self.joint_limits[:, 1]):
                raise ValueError(f"Cartesian IK solution at step {idx} exceeds joint limits.")
            if float(np.max(np.abs(sol.q - knots[-1]))) > max_joint_step:
                raise ValueError(f"Cartesian IK branch jump at step {idx}.")
            knots.append(sol.q)

        knot_arr = np.asarray(knots, dtype=float)
        if len(knot_arr) < 2:
            knot_arr = np.vstack([q0, q0])

        spline = CubicSpline(np.linspace(0.0, 1.0, len(knot_arr)), knot_arr, bc_type="natural")
        limits = self._scaled_limits(speed_scale)
        v_lim, _, _, ee_lim = limits
        joint_len = float(np.sum(np.linalg.norm(np.diff(knot_arr, axis=0), axis=1)))
        knot_pts = forward_kinematics_positions(knot_arr)
        cart_len = float(np.sum(np.linalg.norm(np.diff(knot_pts, axis=0), axis=1)))
        init_dur = max(0.4, 1.9 * joint_len / v_lim, 1.9 * cart_len / ee_lim)
        traj = time_scale_spline(
            self, spline, init_dur, limits, max_attempts=8, tol_ratio=1.02, strict=True,
            cancel_event=cancel_event, metadata=dict(metadata or {"mode": "cartesian"}),
        )
        assert traj is not None
        return traj
