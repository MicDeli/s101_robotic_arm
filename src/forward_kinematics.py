"""Forward kinematics of the LeRobot SO-101 using the Product of Exponentials formula.

    T_0e(q) = exp([S1] q1) exp([S2] q2) ... exp([S5] q5) M

with screw axes S_i and home pose M defined in ``so101_model.py`` (space form).

Interface (as suggested in the project brief)::

    T = forward_kinematics(q)                    # 4x4 homogeneous transform {0} -> {e}
    position, rotation = forward_kinematics_pose(q)
"""
from __future__ import annotations

import math

import numpy as np

from .so101_model import HOME_POSE, JOINT_LIMITS, N_JOINTS, SCREW_AXES

_EYE3 = np.eye(3, dtype=float)
_HOME_R = HOME_POSE[:3, :3].copy()
_HOME_P = HOME_POSE[:3, 3].copy()


def skew(w: np.ndarray) -> np.ndarray:
    """3x3 skew-symmetric matrix [w]x such that [w]x a = w x a."""
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


_W = tuple(skew(SCREW_AXES[i, :3]).copy() for i in range(N_JOINTS))
_W2 = tuple((_W[i] @ _W[i]).copy() for i in range(N_JOINTS))
_V = tuple(SCREW_AXES[i, 3:].copy() for i in range(N_JOINTS))


def exp_twist_revolute(S: np.ndarray, theta: float) -> np.ndarray:
    """Matrix exponential exp([S] theta) for a revolute screw axis S = (w, v), |w| = 1.

    Closed form (Rodrigues):
        R = I + sin(t) [w] + (1 - cos(t)) [w]^2
        p = (I t + (1 - cos t) [w] + (t - sin t) [w]^2) v
    """
    t = float(theta)
    w, v = S[:3], S[3:]
    W = skew(w)
    W2 = W @ W
    s, c = math.sin(t), math.cos(t)
    omc = 1.0 - c
    T = np.eye(4, dtype=float)
    T[:3, :3] = _EYE3 + s * W + omc * W2
    T[:3, 3] = (_EYE3 * t + omc * W + (t - s) * W2) @ v
    return T


def _check_q(q) -> np.ndarray:
    q = np.asarray(q, dtype=float).reshape(-1)
    if q.shape[0] != N_JOINTS:
        raise ValueError(f"expected {N_JOINTS} joint angles (arm joints only), got {q.shape[0]}")
    return q


def _fk_rp(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute (R_0e, p_0e) using precomputed screw-axis skew matrices."""
    R = _EYE3
    p = np.zeros(3, dtype=float)
    for i in range(N_JOINTS):
        t = float(q[i])
        s, c = math.sin(t), math.cos(t)
        omc = 1.0 - c
        W = _W[i]
        W2 = _W2[i]
        R_i = _EYE3 + s * W + omc * W2
        p_i = (_EYE3 * t + omc * W + (t - s) * W2) @ _V[i]
        p = p + R @ p_i
        R = R @ R_i
    return R @ _HOME_R, R @ _HOME_P + p


def forward_kinematics(q) -> np.ndarray:
    """End-effector pose T_0e (4x4) for the 5 arm joint angles q [rad]."""
    q = _check_q(q)
    R, p = _fk_rp(q)
    T = np.eye(4, dtype=float)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def forward_kinematics_pose(q) -> tuple[np.ndarray, np.ndarray]:
    """Return (position (3,), rotation matrix R in SO(3) (3x3)) of the end-effector."""
    q = _check_q(q)
    R, p = _fk_rp(q)
    return p, R


def forward_kinematics_positions(q_mat: np.ndarray) -> np.ndarray:
    """Vectorized batch PoE returning (N, 3) end-effector positions for shape (N, 5)."""
    arr = np.asarray(q_mat, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != N_JOINTS:
        raise ValueError(f"expected shape (N, {N_JOINTS}), got {arr.shape}")
    n = len(arr)
    if n == 0:
        return np.empty((0, 3), dtype=float)
    R = np.broadcast_to(_EYE3, (n, 3, 3)).copy()
    p = np.zeros((n, 3), dtype=float)
    eye_b = _EYE3[None, :, :]
    for i in range(N_JOINTS):
        t = arr[:, i]
        t_c = t[:, None, None]
        s = np.sin(t)[:, None, None]
        c = np.cos(t)[:, None, None]
        omc = 1.0 - c
        W = _W[i][None, :, :]
        W2 = _W2[i][None, :, :]
        R_i = eye_b + s * W + omc * W2
        G_i = eye_b * t_c + omc * W + (t_c - s) * W2
        p_i = G_i @ _V[i]
        p = p + np.einsum("nij,nj->ni", R, p_i)
        R = R @ R_i
    return np.einsum("nij,j->ni", R, _HOME_P) + p


def within_joint_limits(q, margin: float = 0.0) -> bool:
    """True if every joint angle lies inside its limits shrunk by ``margin`` [rad]."""
    q = _check_q(q)
    return bool(np.all(q >= JOINT_LIMITS[:, 0] + margin) and np.all(q <= JOINT_LIMITS[:, 1] - margin))


def joint_frames(q) -> list[np.ndarray]:
    """Frames for plotting: {0}, then one frame per joint located at the point p_i on its
    axis (carried by joints 1..i), then the end-effector frame {e}. Returns 7 4x4 transforms."""
    from .so101_model import AXIS_POINTS

    q = _check_q(q)
    frames = [np.eye(4)]
    T = np.eye(4)
    for i, (S, theta) in enumerate(zip(SCREW_AXES, q)):
        T = T @ exp_twist_revolute(S, theta)
        Ti = T.copy()
        Ti[:3, 3] = (T @ np.r_[AXIS_POINTS[i], 1.0])[:3]
        frames.append(Ti)
    frames.append(T @ HOME_POSE)
    return frames
