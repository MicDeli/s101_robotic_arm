"""Test the single-target Cartesian command planner and reach check."""

import numpy as np
import pytest

from src.forward_kinematics import forward_kinematics
from src.ik_targets import Q0_OFFSET, REACHABLE_GOALS
from src.robot_control import (
    cartesian_workspace_bounds,
    evaluate_target,
    plan_cartesian_command,
    sample_quintic_joint_path,
)
from src.so101_model import JOINT_LIMITS, N_JOINTS

START_Q = np.array([0.2, -0.4, 0.6, -0.3, 0.5])


def test_position_command_plans_and_reaches_target():
    start_position = forward_kinematics(START_Q)[:3, 3]
    target = start_position + np.array([0.0, 0.0, 0.02])

    plan = plan_cartesian_command(target, START_Q, duration=1.0)

    assert plan.ik_result.converged
    assert plan.target.shape == (3,)
    assert plan.target_orientation is None
    assert plan.commands.shape == (51, N_JOINTS)
    assert np.allclose(plan.commands[0], START_Q)
    assert np.allclose(plan.commands[-1], plan.goal_q)
    assert np.all(np.isfinite(plan.commands))
    assert np.all(plan.commands >= JOINT_LIMITS[:, 0])
    assert np.all(plan.commands <= JOINT_LIMITS[:, 1])

    evaluation = evaluate_target(target, plan.goal_q)
    assert evaluation.reached
    assert evaluation.orientation_error is None
    assert evaluation.position_error <= 1e-4


def test_pose_command_plans_and_reaches_target():
    q_goal = np.array(REACHABLE_GOALS["B"])
    target_pose = forward_kinematics(q_goal)
    start_q = q_goal + Q0_OFFSET

    plan = plan_cartesian_command(target_pose, start_q, duration=1.0)

    assert plan.ik_result.converged
    assert plan.target_orientation is not None
    np.testing.assert_allclose(plan.target_orientation, target_pose[:3, :3])
    evaluation = evaluate_target(target_pose, plan.goal_q)
    assert evaluation.reached
    assert evaluation.orientation_error is not None
    assert evaluation.orientation_error <= 1e-3


def test_sample_quintic_joint_path_has_correct_endpoints():
    goal_q = START_Q + 0.1
    times = np.linspace(0.0, 2.0, 21)

    commands = sample_quintic_joint_path(START_Q, goal_q, times, 2.0)

    assert commands.shape == (21, N_JOINTS)
    assert np.allclose(commands[0], START_Q)
    assert np.allclose(commands[-1], goal_q)
    assert np.all(np.isfinite(commands))


def test_evaluate_target_detects_unreached_position():
    q = START_Q
    target = forward_kinematics(q)[:3, 3] + np.array([0.01, 0.0, 0.0])

    evaluation = evaluate_target(target, q)

    assert not evaluation.reached
    assert evaluation.position_error > 1e-4


def test_workspace_bounds_contain_home_position():
    lower, upper = cartesian_workspace_bounds(n_samples=1, seed=0)
    home = forward_kinematics(np.zeros(N_JOINTS))[:3, 3]

    assert lower.shape == (3,)
    assert upper.shape == (3,)
    assert np.all(lower < upper)
    assert np.all(home >= lower)
    assert np.all(home <= upper)


def test_unreachable_target_raises_clear_error():
    with pytest.raises(ValueError, match="IK did not converge"):
        plan_cartesian_command(np.array([0.5, 0.0, 0.0]), np.zeros(N_JOINTS))


def test_invalid_duration_is_rejected():
    with pytest.raises(ValueError, match="duration"):
        plan_cartesian_command(np.zeros(3), START_Q, duration=0.0)
