"""Continuous tilted Cartesian figure eight as a physics-annotated joint ``Trajectory``."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from .dynamics import SO101Dynamics
from .forward_kinematics import forward_kinematics, forward_kinematics_pose
from .inverse_kinematics import inverse_kinematics
from .motion_profiles import figure_eight
from .robot_control import plan_cartesian_waypoints
from .so101_model import JOINT_LIMITS, START_Q
from .trajectory import Trajectory

PLAN_SAMPLES = 241
HALF_WIDTH_M = 0.090
HALF_HEIGHT_M = 0.054
TILT_RAD = float(np.deg2rad(30.0))
MAX_JOINT_STEP_RAD = float(np.deg2rad(3.0))
RAMP_S = 0.5


def _quintic_velocity_ramp(tau: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (integral, value, d/dtau, d2/dtau2) of the normalized C2 quintic ramp on [0, 1]."""
    val = tau**3 * (10.0 - 15.0 * tau + 6.0 * tau**2)
    d1 = 30.0 * tau**2 * (1.0 - tau) ** 2
    d2 = 60.0 * tau * (1.0 - tau) * (1.0 - 2.0 * tau)
    integ = tau**4 * (2.5 - 3.0 * tau + tau**2)
    return integ, val, d1, d2


def phase_profile(
    times: np.ndarray, loops: int, t_ramp: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Loop phase u(t) and its derivatives: quintic ramp-in, constant cruise, quintic ramp-out."""
    dur = times[-1]
    t_ramp = min(t_ramp, 0.45 * dur)
    v_u = float(loops) / max(dur - t_ramp, 1e-6)
    u, u_d, u_dd, u_ddd = (np.zeros_like(times) for _ in range(4))

    m_in = times < t_ramp
    m_out = times > dur - t_ramp
    m_mid = ~(m_in | m_out)
    if np.any(m_in):
        integ, val, d1, d2 = _quintic_velocity_ramp(times[m_in] / t_ramp)
        u[m_in] = v_u * t_ramp * integ
        u_d[m_in] = v_u * val
        u_dd[m_in] = (v_u / t_ramp) * d1
        u_ddd[m_in] = (v_u / t_ramp**2) * d2
    u[m_mid] = 0.5 * v_u * t_ramp + v_u * (times[m_mid] - t_ramp)
    u_d[m_mid] = v_u
    if np.any(m_out):
        integ, val, d1, d2 = _quintic_velocity_ramp(np.clip((dur - times[m_out]) / t_ramp, 0.0, 1.0))
        u[m_out] = float(loops) - v_u * t_ramp * integ
        u_d[m_out] = v_u * val
        u_dd[m_out] = -(v_u / t_ramp) * d1
        u_ddd[m_out] = (v_u / t_ramp**2) * d2
    return u, u_d, u_dd, u_ddd


def _close_periodic_ik(
    joint_plan: np.ndarray,
    waypoints: np.ndarray,
    u_plan: np.ndarray,
    *,
    position_tol: float = 2e-5,
    passes: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Eliminate IK nullspace holonomy drift at u=1 so the periodic spline has no seam jump."""
    qp = joint_plan.copy()
    residuals = np.zeros(len(waypoints) - 1, dtype=float)
    lower, upper = JOINT_LIMITS.T
    for _ in range(passes):
        delta = qp[-1] - qp[0]
        if float(np.max(np.abs(delta))) <= 1e-6:
            break
        q_next = qp.copy()
        q_next[-1] = q_next[0]
        for k in range(1, len(qp) - 1):
            seed = np.clip(qp[k] - u_plan[k] * delta, lower, upper)
            sol = inverse_kinematics(waypoints[k], seed, position_tol=position_tol)
            if not sol.converged or np.any(sol.q < lower) or np.any(sol.q > upper):
                raise ValueError(f"Periodic IK closure failed at knot {k}/{len(qp) - 1}.")
            q_next[k] = sol.q
            residuals[k - 1] = sol.position_error
        qp = q_next
    qp[-1] = qp[0]
    residuals[-1] = float(np.linalg.norm(forward_kinematics(qp[-1])[:3, 3] - waypoints[-1]))
    return qp, residuals


def build_figure_eight_trajectory(
    duration_s: float,
    loops: int,
    dynamics: SO101Dynamics,
    *,
    control_hz: float,
) -> tuple[np.ndarray, Trajectory, np.ndarray]:
    """Return (center, trajectory, ik_residuals) for ``loops`` seamless figure-eight loops.

    IK is solved on a linear (unwarped) phase, relaxed for exact joint-space loop closure,
    and fitted with a periodic C2 spline so loop boundaries have continuous velocity and
    acceleration.
    """
    center = forward_kinematics(START_Q)[:3, 3]
    u_plan = np.linspace(0.0, 1.0, PLAN_SAMPLES)
    waypoints = figure_eight(
        center, u_plan, half_width_m=HALF_WIDTH_M, half_height_m=HALF_HEIGHT_M,
        tilt_rad=TILT_RAD, warp=False,
    )
    joint_plan, residuals = plan_cartesian_waypoints(
        waypoints[1:], START_Q, position_tol=2e-5, max_joint_step=MAX_JOINT_STEP_RAD
    )
    joint_plan, residuals = _close_periodic_ik(joint_plan, waypoints, u_plan, position_tol=2e-5)
    spline = CubicSpline(u_plan, joint_plan, axis=0, bc_type="periodic")

    dt = 1.0 / control_hz
    t_ramp = min(RAMP_S, 0.35 * duration_s * loops)
    steps = max(2, int(round((loops * duration_s + t_ramp) * control_hz)))
    times = np.arange(steps + 1, dtype=float) * dt
    u, u_d, u_dd, u_ddd = phase_profile(times, loops, t_ramp)

    u_mod = np.mod(u, 1.0)
    u_mod[-1] = 0.0
    qp, qpp, qppp = spline(u_mod, 1), spline(u_mod, 2), spline(u_mod, 3)
    ud, udd, uddd = u_d[:, None], u_dd[:, None], u_ddd[:, None]
    q = spline(u_mod)
    qd = qp * ud
    qdd = qpp * ud**2 + qp * udd
    qddd = qppp * ud**3 + 3.0 * qpp * ud * udd + qp * uddd
    q[0] = q[-1] = joint_plan[0]
    for arr in (qd, qdd, qddd):
        arr[0] = arr[-1] = 0.0

    traj = Trajectory(
        times=times,
        positions=q,
        velocities=qd,
        accelerations=qdd,
        jerks=qddd,
        dt=dt,
        cartesian_positions=np.array([forward_kinematics_pose(qi)[0] for qi in q]),
        estimated_torques=np.array(
            [dynamics.inverse_dynamics(a, b, c).total_nm for a, b, c in zip(q, qd, qdd)]
        ),
        metadata={
            "mode": "figure_eight",
            "duration_per_loop_s": duration_s,
            "loops": loops,
            "continuous_loops": True,
            "max_ik_residual_m": float(residuals.max()),
        },
    )
    return center, traj, residuals
