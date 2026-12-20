"""Generate and sample trajectories in the SO-101 base frame."""

import numpy as np


def quintic_blend(progress: float | np.ndarray) -> float | np.ndarray:
    """Map normalized time to progress with zero endpoint velocity and acceleration."""
    return progress**3 * (10.0 - 15.0 * progress + 6.0 * progress**2)


def figure_eight(
    center: np.ndarray,
    progress: np.ndarray,
    *,
    half_width_m: float,
    half_height_m: float,
    tilt_rad: float,
) -> np.ndarray:
    """Sample a tilted figure eight at normalized times in [0, 1]."""
    phase = 2.0 * np.pi * quintic_blend(progress)
    y = half_width_m * np.sin(phase)
    across = half_height_m * np.sin(2.0 * phase)
    return center + np.column_stack(
        (across * np.cos(tilt_rad), y, across * np.sin(tilt_rad))
    )


def interpolate_joint_path(joint_plan: np.ndarray, progress: np.ndarray) -> np.ndarray:
    """Linearly sample uniformly timed joint waypoints at normalized times."""
    plan_progress = np.linspace(0.0, 1.0, len(joint_plan))
    return np.column_stack([
        np.interp(progress, plan_progress, joint_plan[:, axis])
        for axis in range(joint_plan.shape[1])
    ])
