"""Pure time-scaling and path-sampling primitives shared by planners and demos."""
from __future__ import annotations

import numpy as np


def quintic_blend(progress: float | np.ndarray) -> float | np.ndarray:
    """Map normalized time to progress with zero endpoint velocity and acceleration."""
    return progress**3 * (10.0 - 15.0 * progress + 6.0 * progress**2)


def quintic_derivatives(u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (s, ds/du, d2s/du2, d3s/du3) for quintic time scaling on [0, 1]."""
    s = quintic_blend(u)
    ds = 30.0 * u**2 * (1.0 - u) ** 2
    dds = 60.0 * u * (1.0 - u) * (1.0 - 2.0 * u)
    ddds = 60.0 * (1.0 - 6.0 * u + 6.0 * u**2)
    return s, ds, dds, ddds


def figure_eight(
    center: np.ndarray,
    progress: np.ndarray,
    *,
    half_width_m: float,
    half_height_m: float,
    tilt_rad: float,
    warp: bool = True,
) -> np.ndarray:
    """Sample a tilted figure eight at normalized times in [0, 1].

    With ``warp=True`` the phase follows a quintic blend (rest-to-rest); with
    ``warp=False`` the phase is linear, giving a closed periodic curve.
    """
    phase = 2.0 * np.pi * (quintic_blend(progress) if warp else progress)
    x = half_width_m * np.sin(phase)
    across = half_height_m * np.sin(2.0 * phase)
    return center + np.column_stack((x, across * np.cos(tilt_rad), across * np.sin(tilt_rad)))


def interpolate_joint_path(joint_plan: np.ndarray, progress: np.ndarray) -> np.ndarray:
    """Linearly sample uniformly timed joint waypoints at normalized times."""
    plan_progress = np.linspace(0.0, 1.0, len(joint_plan))
    return np.column_stack(
        [np.interp(progress, plan_progress, joint_plan[:, j]) for j in range(joint_plan.shape[1])]
    )


def eval_quintic_spline(
    spline, steps: int, dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a CubicSpline under quintic time-scaling s(t/T), returning (q, qd, qdd, qddd)."""
    dur = steps * dt
    u = np.linspace(0.0, 1.0, steps + 1)
    s, ds, dds, ddds = quintic_derivatives(u)
    q = spline(s)
    qp, qpp, qppp = spline(s, 1), spline(s, 2), spline(s, 3)
    ds_c, dds_c, ddds_c = ds[:, None], dds[:, None], ddds[:, None]
    qd = (qp * ds_c) / dur
    qdd = (qpp * ds_c**2 + qp * dds_c) / (dur**2)
    qddd = (qppp * ds_c**3 + 3.0 * qpp * ds_c * dds_c + qp * ddds_c) / (dur**3)
    return q, qd, qdd, qddd
