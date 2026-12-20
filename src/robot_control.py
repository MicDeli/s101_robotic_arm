"""Plan joint waypoints from base-frame Cartesian targets."""

from dataclasses import dataclass
from functools import lru_cache
import itertools

import numpy as np
from scipy.spatial.transform import Rotation

from .forward_kinematics import forward_kinematics
from .inverse_kinematics import IKResult, inverse_kinematics
from .so101_model import JOINT_LIMITS, N_JOINTS
from .trajectory import quintic_blend


@dataclass(frozen=True)
class CartesianCommandPlan:
    """A single Cartesian target and its sampled joint-space trajectory."""

    target: np.ndarray
    target_position: np.ndarray
    target_orientation: np.ndarray | None
    start_q: np.ndarray
    goal_q: np.ndarray
    ik_result: IKResult
    times: np.ndarray
    commands: np.ndarray
    duration: float
    command_hz: float


@dataclass(frozen=True)
class TargetEvaluation:
    """Reach result for a position or pose target."""

    position_error: float
    orientation_error: float | None
    reached: bool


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


def sample_quintic_joint_path(
    start_q: np.ndarray,
    goal_q: np.ndarray,
    times: np.ndarray,
    duration: float,
) -> np.ndarray:
    """Sample a quintic joint-space move from start_q to goal_q at ``times``."""
    start_q = np.asarray(start_q, dtype=float)
    goal_q = np.asarray(goal_q, dtype=float)
    times = np.asarray(times, dtype=float)
    if start_q.shape != (N_JOINTS,) or goal_q.shape != (N_JOINTS,):
        raise ValueError(f"Expected two joint vectors of length {N_JOINTS}.")
    if not np.all(np.isfinite(start_q)) or not np.all(np.isfinite(goal_q)):
        raise ValueError("Joint vectors must be finite.")
    if times.ndim != 1 or len(times) == 0 or not np.all(np.isfinite(times)):
        raise ValueError("Expected one or more finite sample times.")
    if not np.isfinite(duration) or duration <= 0.0:
        raise ValueError("Trajectory duration must be positive and finite.")

    progress = np.clip(times / duration, 0.0, 1.0)
    blend = np.asarray(quintic_blend(progress), dtype=float).reshape(-1, 1)
    return start_q + blend * (goal_q - start_q)


def plan_cartesian_command(
    target: np.ndarray,
    start_q: np.ndarray,
    *,
    duration: float = 2.0,
    command_hz: float = 50.0,
    position_tol: float = 1e-4,
    orientation_tol: float = 1e-3,
    command_limits: np.ndarray | None = None,
) -> CartesianCommandPlan:
    """Plan a quintic joint trajectory to a Cartesian position or pose target.

    ``target`` is either a base-frame position of shape (3,) or a homogeneous
    transform of shape (4, 4). The returned commands are sampled at
    ``command_hz`` and start at ``start_q``.
    """
    target = np.asarray(target, dtype=float)
    start_q = np.asarray(start_q, dtype=float)
    if target.shape not in ((3,), (4, 4)):
        raise ValueError("Expected a position of shape (3,) or a pose of shape (4, 4).")
    if not np.all(np.isfinite(target)):
        raise ValueError("The target must contain finite values.")
    if start_q.shape != (N_JOINTS,) or not np.all(np.isfinite(start_q)):
        raise ValueError(f"Expected {N_JOINTS} finite initial joint angles.")
    if not np.isfinite(duration) or duration <= 0.0:
        raise ValueError("Trajectory duration must be positive and finite.")
    if not np.isfinite(command_hz) or command_hz <= 0.0:
        raise ValueError("Command frequency must be positive and finite.")
    if not np.isfinite(position_tol) or position_tol <= 0.0:
        raise ValueError("Position tolerance must be positive and finite.")
    if not np.isfinite(orientation_tol) or orientation_tol <= 0.0:
        raise ValueError("Orientation tolerance must be positive and finite.")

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

    result = inverse_kinematics(
        target,
        start_q,
        position_tol=position_tol,
        orientation_tol=orientation_tol,
    )
    if not result.converged:
        rot = (
            "free"
            if result.orientation_error is None
            else f"{result.orientation_error:.3e} rad"
        )
        raise ValueError(
            "IK did not converge for the target: "
            f"position error {result.position_error * 1000:.3f} mm, "
            f"orientation error {rot}."
        )
    if not np.all(np.isfinite(result.q)) or np.any(result.q < lower) or np.any(
        result.q > upper
    ):
        raise ValueError("The IK solution exceeds joint or command limits.")

    sample_count = int(np.ceil(duration * command_hz)) + 1
    times = np.linspace(0.0, duration, sample_count)
    commands = sample_quintic_joint_path(start_q, result.q, times, duration)

    if target.shape == (3,):
        target_position = target.copy()
        target_orientation = None
    else:
        target_position = target[:3, 3].copy()
        target_orientation = target[:3, :3].copy()

    return CartesianCommandPlan(
        target=target.copy(),
        target_position=target_position,
        target_orientation=target_orientation,
        start_q=start_q.copy(),
        goal_q=result.q.copy(),
        ik_result=result,
        times=times,
        commands=commands,
        duration=duration,
        command_hz=command_hz,
    )


def evaluate_target(
    target: np.ndarray,
    q: np.ndarray,
    *,
    position_tol: float = 1e-4,
    orientation_tol: float = 1e-3,
) -> TargetEvaluation:
    """Check a measured joint configuration against a position or pose target."""
    target = np.asarray(target, dtype=float)
    q = np.asarray(q, dtype=float)
    if target.shape not in ((3,), (4, 4)):
        raise ValueError("Expected a position of shape (3,) or a pose of shape (4, 4).")
    if q.shape != (N_JOINTS,) or not np.all(np.isfinite(q)):
        raise ValueError(f"Expected {N_JOINTS} finite joint angles.")
    if not np.all(np.isfinite(target)):
        raise ValueError("The target must contain finite values.")
    if not np.isfinite(position_tol) or position_tol <= 0.0:
        raise ValueError("Position tolerance must be positive and finite.")
    if not np.isfinite(orientation_tol) or orientation_tol <= 0.0:
        raise ValueError("Orientation tolerance must be positive and finite.")

    achieved = forward_kinematics(q)
    target_position = target[:3, 3] if target.shape == (4, 4) else target
    position_error = float(np.linalg.norm(target_position - achieved[:3, 3]))

    orientation_error = None
    if target.shape == (4, 4):
        R_error = target[:3, :3] @ achieved[:3, :3].T
        orientation_error = float(Rotation.from_matrix(R_error).magnitude())

    reached = position_error <= position_tol and (
        orientation_error is None or orientation_error <= orientation_tol
    )
    return TargetEvaluation(position_error, orientation_error, reached)


@lru_cache(maxsize=1)
def cartesian_workspace_bounds(
    n_samples: int = 2000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Approximate base-frame position bounds from the joint-limit workspace.

    The bounds are an axis-aligned box that contains sampled reachable points.
    They are intentionally slightly loose; IK still decides whether a point is
    actually reachable.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1.")
    corners = np.array(list(itertools.product(*JOINT_LIMITS)), dtype=float)
    rng = np.random.default_rng(seed)
    random_q = rng.uniform(
        JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1], size=(n_samples, N_JOINTS)
    )
    samples = np.vstack((np.zeros((1, N_JOINTS)), corners, random_q))
    positions = np.array([forward_kinematics(q)[:3, 3] for q in samples])
    margin = 0.01
    return positions.min(axis=0) - margin, positions.max(axis=0) + margin


def prompt_and_plan_cartesian_target(
    start_q: np.ndarray,
    *,
    duration: float = 2.0,
    command_hz: float = 50.0,
    command_limits: np.ndarray | None = None,
) -> CartesianCommandPlan:
    """Prompt for x, y, z, show the workspace limits, and plan the move.

    The prompt repeats until the point is inside the approximate workspace and
    IK finds a valid joint solution. Enter ``q``, ``quit``, ``exit``, or a blank
    line to abort.
    """
    lower, upper = cartesian_workspace_bounds()
    print("Approximate Cartesian workspace limits in the base frame [m]:")
    for name, lo, hi in zip(("x", "y", "z"), lower, upper):
        print(f"  {name}: {lo:+.3f} .. {hi:+.3f}")
    print("Enter a target as three numbers: x y z (or q to quit).")

    while True:
        try:
            text = input("target x y z: ").strip()
        except EOFError as error:
            raise SystemExit("No target entered.") from error
        if text.lower() in {"", "q", "quit", "exit"}:
            raise SystemExit("No target entered.")
        parts = text.replace(",", " ").split()
        if len(parts) != 3:
            print("Please enter exactly three numbers, for example: 0.34 -0.06 0.24")
            continue
        try:
            target = np.array([float(part) for part in parts])
        except ValueError:
            print("Those values are not numbers. Try again.")
            continue
        if not np.all(np.isfinite(target)):
            print("The target must contain finite values. Try again.")
            continue

        outside = (target < lower) | (target > upper)
        if np.any(outside):
            print("Target is outside the approximate workspace limits:")
            for name, value, lo, hi, bad in zip(
                ("x", "y", "z"), target, lower, upper, outside
            ):
                if bad:
                    print(f"  {name} = {value:+.4f} m is not in [{lo:+.3f}, {hi:+.3f}] m")
            print("Enter a point inside the limits.")
            continue

        try:
            return plan_cartesian_command(
                target,
                start_q,
                duration=duration,
                command_hz=command_hz,
                command_limits=command_limits,
            )
        except ValueError as error:
            print(f"Could not plan this target: {error}")
            print("The point is inside the box but IK could not reach it; try a nearby point.")
