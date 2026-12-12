"""Plan joint waypoints from base-frame Cartesian position targets."""

import numpy as np

from .inverse_kinematics import inverse_kinematics
from .so101_model import JOINT_LIMITS, N_JOINTS


def plan_cartesian_waypoints(
    targets: np.ndarray,
    start_q: np.ndarray,
    *,
    command_limits: np.ndarray | None = None,
    position_tol: float = 1e-4,
    max_joint_step: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a joint path starting at start_q and one IK residual per target.

    Targets exclude the starting position. Joint angles and maximum steps are
    in radians. Targets, tolerance, and residuals are in metres.
    """
    targets = np.asarray(targets, dtype=float)
    start_q = np.asarray(start_q, dtype=float)
    if targets.ndim != 2 or targets.shape[1] != 3 or len(targets) == 0:
        raise ValueError("Expected one or more Cartesian positions of shape (n, 3).")
    if not np.all(np.isfinite(targets)):
        raise ValueError("Cartesian targets must be finite.")
    if start_q.shape != (N_JOINTS,) or not np.all(np.isfinite(start_q)):
        raise ValueError(f"Expected {N_JOINTS} finite initial joint angles.")
    if max_joint_step is not None and (
        not np.isfinite(max_joint_step) or max_joint_step <= 0.0
    ):
        raise ValueError("The maximum joint step must be positive and finite.")

    lower, upper = JOINT_LIMITS.T
    if command_limits is not None:
        command_limits = np.asarray(command_limits, dtype=float)
        if command_limits.shape != JOINT_LIMITS.shape or not np.all(
            np.isfinite(command_limits)
        ):
            raise ValueError(f"Expected finite command limits of shape ({N_JOINTS}, 2).")
        command_min, command_max = command_limits.T
        lower = np.maximum(lower, command_min)
        upper = np.minimum(upper, command_max)
    if np.any(lower > upper):
        raise ValueError("Command limits do not overlap the SO-101 joint limits.")
    if np.any(start_q < lower) or np.any(start_q > upper):
        raise ValueError("The starting configuration exceeds joint or command limits.")

    joint_plan = np.empty((len(targets) + 1, N_JOINTS))
    residuals = np.empty(len(targets))
    joint_plan[0] = start_q
    for index, target in enumerate(targets, start=1):
        # The previous solution keeps IK on a continuous branch of the path.
        previous_q = joint_plan[index - 1]
        solution = inverse_kinematics(target, previous_q, position_tol=position_tol)
        if not solution.converged:
            raise ValueError(
                f"IK failed at target {index}/{len(targets)}. "
                f"Residual: {solution.position_error * 1000:.3f} mm"
            )
        if not np.all(np.isfinite(solution.q)) or np.any(solution.q < lower) or np.any(
            solution.q > upper
        ):
            raise ValueError(f"Target {index} exceeds joint or command limits.")
        joint_step = np.max(np.abs(solution.q - previous_q))
        if max_joint_step is not None and joint_step > max_joint_step:
            raise ValueError(
                f"Target {index} requires a joint step of "
                f"{np.rad2deg(joint_step):.2f} deg."
            )
        joint_plan[index] = solution.q
        residuals[index - 1] = solution.position_error

    return joint_plan, residuals
