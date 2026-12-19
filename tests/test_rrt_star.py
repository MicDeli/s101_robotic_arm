"""Unit tests for Jacobian singularity metrics and 5D joint-space RRT*."""
from __future__ import annotations

import sys
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.collision import BoxObstacle, CollisionChecker, SphereObstacle  # noqa: E402
from src.config import CollisionConfig, CostWeights, RRTStarConfig  # noqa: E402
from src.dynamics import SO101Dynamics  # noqa: E402
from src.forward_kinematics import forward_kinematics  # noqa: E402
from src.jacobian import manipulability, min_singular_value  # noqa: E402
from src.rrt_star import RRTStarPlanner  # noqa: E402
from src.so101_model import N_JOINTS  # noqa: E402


def test_jacobian_singularity_metrics():
    q_good = np.array([0.2, -0.4, 0.6, -0.3, 0.5])
    # Stretched arm (shoulder_lift=0, elbow_flex=0, wrist_flex=0) has lower vertical manipulability.
    q_stretch = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
    assert min_singular_value(q_good) > 0.0
    assert manipulability(q_good) > 0.0
    assert min_singular_value(q_stretch) >= 0.0


def test_rrt_star_deterministic_and_avoids_obstacle():
    q_start = np.array([0.8, -0.4, 0.6, -0.3, 0.0])
    q_goal = np.array([-0.8, -0.4, 0.6, -0.3, 0.0])
    p_mid = forward_kinematics(0.5 * (q_start + q_goal))[:3, 3]

    checker = CollisionChecker(
        CollisionConfig(safety_margin_m=0.015, edge_step_rad=0.04),
        obstacles=[SphereObstacle("blocker", tuple(p_mid), 0.07)],
    )
    assert checker.check_edge(q_start, q_goal).violates_margin

    cfg = RRTStarConfig(max_iterations=500, timeout_s=4.0, seed=123, smooth_iterations=50)
    planner = RRTStarPlanner(checker, cfg)

    res1 = planner.plan(q_start, q_goal)
    res2 = planner.plan(q_start, q_goal)
    assert res1.success and res2.success
    assert np.allclose(res1.path, res2.path)
    assert len(res1.path) >= 3  # Must route around the blocker, not straight line.
    assert res1.cost <= res1.raw_cost + 1e-9
    assert not checker.check_trajectory(res1.path).violates_margin


def test_rrt_star_box_obstacle_and_torque_singularity_weights():
    q_start = np.array([0.6, -0.3, 0.5, -0.2, 0.0])
    q_goal = np.array([-0.6, -0.3, 0.5, -0.2, 0.0])
    p_mid = forward_kinematics(0.5 * (q_start + q_goal))[:3, 3]

    checker = CollisionChecker(
        CollisionConfig(safety_margin_m=0.012),
        obstacles=[BoxObstacle("wall", tuple(p_mid - [0.04, 0.04, 0.12]), tuple(p_mid + [0.04, 0.04, 0.12]))],
    )
    dyn = SO101Dynamics()
    cfg = RRTStarConfig(
        max_iterations=500,
        timeout_s=4.0,
        seed=7,
        weights=CostWeights(distance=1.0, clearance=0.5, joint_limits=0.2, torque=0.2, singularity=0.2),
    )
    planner = RRTStarPlanner(checker, cfg, dynamics=dyn)
    res = planner.plan(q_start, q_goal)
    assert res.success
    assert res.min_clearance_m >= 0.012
    assert np.allclose(res.path[0], q_start)
    assert np.allclose(res.path[-1], q_goal)


def test_rrt_star_cancellation_and_unreachable():
    checker = CollisionChecker()
    planner = RRTStarPlanner(checker, RRTStarConfig(max_iterations=5000, timeout_s=5.0))
    cancel = threading.Event()
    cancel.set()
    res_cancel = planner.plan(np.zeros(N_JOINTS), np.array([0.5, -0.4, 0.5, -0.2, 0.0]), cancel_event=cancel)
    assert res_cancel.cancelled
    assert not res_cancel.success

    # Impossible goal inside an obstacle spanning the gripper.
    p_goal = forward_kinematics(np.array([0.2, -0.4, 0.6, -0.3, 0.0]))[:3, 3]
    checker.add_obstacle(SphereObstacle("cover_goal", tuple(p_goal), 0.05))
    res_fail = planner.plan(np.zeros(N_JOINTS), np.array([0.2, -0.4, 0.6, -0.3, 0.0]))
    assert not res_fail.success
