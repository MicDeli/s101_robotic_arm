"""C2 cubic-spline time-scaling and multi-waypoint blending helpers for TrajectoryGenerator."""
from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.interpolate import CubicSpline

from .forward_kinematics import forward_kinematics_positions
from .motion_profiles import eval_quintic_spline, quintic_derivatives

if TYPE_CHECKING:
    from .trajectory import Trajectory, TrajectoryGenerator


def time_scale_spline(
    gen: "TrajectoryGenerator",
    spline: CubicSpline,
    init_dur: float,
    limits: tuple[float, float, float, float],
    *,
    max_attempts: int,
    tol_ratio: float,
    strict: bool,
    cancel_event: threading.Event | None,
    metadata: dict[str, Any],
) -> "Trajectory | None":
    """Iteratively stretch a quintic-timed CubicSpline until kinematic, torque, and collision bounds hold."""
    from .trajectory import Trajectory

    v_lim, a_lim, j_lim, ee_lim = limits
    dt = gen.config.dt
    dur = init_dur
    for attempt in range(max_attempts):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Trajectory generation cancelled.")
        steps = max(2, int(np.ceil(dur / dt)))
        dur_step = steps * dt
        q, qd, qdd, qddd = eval_quintic_spline(spline, steps, dt)

        if not gen._within_joint_bounds(q):
            if strict:
                raise ValueError("Trajectory waypoints exceed configured joint position limits.")
            return None

        cart = forward_kinematics_positions(q)
        ee_speeds = np.linalg.norm(np.diff(cart, axis=0), axis=1) / dt
        peak_ee = float(np.max(ee_speeds)) if len(ee_speeds) else 0.0
        ratio = max(
            1.0,
            float(np.max(np.abs(qd))) / v_lim,
            float(np.sqrt(np.max(np.abs(qdd)) / a_lim)),
            float(np.cbrt(np.max(np.abs(qddd)) / j_lim)),
            peak_ee / ee_lim,
        )
        if ratio > tol_ratio:
            dur = max(dur_step * ratio * (1.04 if strict else 1.0), dur_step + dt)
            continue

        feas_ok, taus = gen._check_torques(q, qd, qdd)
        if not feas_ok:
            if strict and not gen._static_torques_ok(q):
                raise ValueError("Cartesian path violates static motor torque limits.")
            if attempt < max_attempts - 1:
                dur *= 1.35
                continue
            if strict:
                raise ValueError("Cartesian path violates dynamic motor torque limits.")
            return None

        if gen.collision is not None:
            col_rep = gen.collision.check_trajectory(q, stop_on_margin=True)
            if col_rep.in_collision or col_rep.violates_margin:
                if strict:
                    raise ValueError(
                        f"Cartesian trajectory violates collision margin: {col_rep.closest_pair} "
                        f"({col_rep.min_clearance_m * 1000:.1f} mm)."
                    )
                return None

        return Trajectory(
            times=np.arange(len(q), dtype=float) * dt,
            positions=q,
            velocities=qd,
            accelerations=qdd,
            jerks=qddd,
            dt=dt,
            cartesian_positions=cart,
            estimated_torques=taus,
            metadata=metadata,
        )
    return None


def try_blended_spline_path(
    gen: "TrajectoryGenerator",
    pts: np.ndarray,
    limits: tuple[float, float, float, float],
    cancel_event: threading.Event | None,
    metadata: dict[str, Any] | None,
) -> "Trajectory | None":
    """Attempt a C2 natural cubic-spline blend across multi-waypoint joint paths."""
    diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = [0] + [i + 1 for i, d in enumerate(diffs) if d > 1e-6]
    if keep[-1] != len(pts) - 1:
        keep.append(len(pts) - 1)
    clean = pts[keep]
    if len(clean) <= 2:
        return None

    seg_lens = np.linalg.norm(np.diff(clean, axis=0), axis=1)
    total_len = float(np.sum(seg_lens))
    if total_len < 1e-6:
        return None
    u_knots = np.concatenate([[0.0], np.cumsum(seg_lens) / total_len])
    spline = CubicSpline(u_knots, clean, axis=0, bc_type="natural")

    v_lim, a_lim, j_lim, _ = limits
    sg, dsg, ddsg, dddsg = quintic_derivatives(np.linspace(0.0, 1.0, 201))
    qp, qpp, qppp = spline(sg, 1), spline(sg, 2), spline(sg, 3)
    ds, dds, ddds = dsg[:, None], ddsg[:, None], dddsg[:, None]
    init_dur = max(
        gen.config.dt * 2,
        float(np.max(np.abs(qp * ds))) / v_lim,
        float(np.sqrt(np.max(np.abs(qpp * ds**2 + qp * dds)) / a_lim)),
        float(np.cbrt(np.max(np.abs(qppp * ds**3 + 3.0 * qpp * ds * dds + qp * ddds)) / j_lim)),
    )
    meta = dict(metadata or {})
    meta.setdefault("waypoint_blended", True)
    return time_scale_spline(
        gen, spline, init_dur, limits, max_attempts=6, tol_ratio=1.001, strict=False,
        cancel_event=cancel_event, metadata=meta,
    )
