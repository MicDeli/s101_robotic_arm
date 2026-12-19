"""Unit tests for SO-101 full-robot collision detection and scene visualization."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.so101_model import START_Q  # noqa: E402
from src.collision import (  # noqa: E402
    BoxObstacle,
    CapsuleObstacle,
    CollisionChecker,
    SphereObstacle,
    segment_box_closest,
)
from src.config import CollisionConfig  # noqa: E402
from src.forward_kinematics import forward_kinematics  # noqa: E402
from src.so101_model import N_JOINTS  # noqa: E402
from tools.visualize_scene import render_scene  # noqa: E402


def test_nominal_configurations_are_collision_free():
    checker = CollisionChecker(CollisionConfig(safety_margin_m=0.015))
    for q in (np.zeros(N_JOINTS), START_Q):
        rep = checker.check_configuration(q)
        assert not rep.in_collision
        assert not rep.violates_margin
        assert rep.min_clearance_m >= 0.015


def test_table_collision_detected():
    checker = CollisionChecker(CollisionConfig(safety_margin_m=0.01, table_z_m=0.0))
    # Pitch shoulder and elbow sharply downward into the table.
    q_down = np.array([0.0, 1.5, 0.4, 0.4, 0.0])
    rep = checker.check_configuration(q_down)
    assert rep.in_collision
    assert any(d.kind == "table" for d in rep.violations)


def test_self_collision_detected():
    checker = CollisionChecker(CollisionConfig(safety_margin_m=0.01))
    # Fold elbow & wrist back onto shoulder/upper_arm.
    q_fold = np.array([0.0, -0.5, 1.65, 1.60, 0.0])
    rep = checker.check_configuration(q_fold)
    assert rep.violates_margin
    assert any(d.kind == "self" for d in rep.violations)


def test_sphere_box_capsule_obstacles_and_clearances():
    # Segment-to-box sanity check.
    dist, c_seg, c_box = segment_box_closest(
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.4, 0.2, -0.1]),
        np.array([0.6, 0.4, 0.1]),
    )
    assert np.isclose(dist, 0.2, atol=1e-6)
    assert np.allclose(c_seg, [0.4, 0.0, 0.0], atol=1e-4) or (0.4 <= c_seg[0] <= 0.6)
    assert np.isclose(c_box[1], 0.2, atol=1e-6)

    ee_start = forward_kinematics(START_Q)[:3, 3]
    sphere = SphereObstacle("ball", tuple(ee_start), 0.04)
    checker = CollisionChecker(CollisionConfig(safety_margin_m=0.01), obstacles=[sphere])
    rep_s = checker.check_configuration(START_Q)
    assert rep_s.in_collision
    assert any(d.kind == "obstacle" and d.pair[1] == "ball" for d in rep_s.violations)

    checker.clear_obstacles()
    box = BoxObstacle("block", tuple(ee_start - 0.03), tuple(ee_start + 0.03))
    checker.add_obstacle(box)
    rep_b = checker.check_configuration(START_Q)
    assert rep_b.in_collision
    assert any(d.kind == "obstacle" and d.pair[1] == "block" for d in rep_b.violations)

    checker.clear_obstacles()
    cap = CapsuleObstacle("post", tuple(ee_start - [0, 0, 0.05]), tuple(ee_start + [0, 0, 0.05]), 0.02)
    checker.add_obstacle(cap)
    rep_c = checker.check_configuration(START_Q)
    assert rep_c.in_collision


def test_swept_trajectory_catches_mid_path_obstacle():
    q_left = np.array([0.8, -0.4, 0.6, -0.3, 0.0])
    q_right = np.array([-0.8, -0.4, 0.6, -0.3, 0.0])
    p_mid = forward_kinematics(0.5 * (q_left + q_right))[:3, 3]

    checker = CollisionChecker(
        CollisionConfig(safety_margin_m=0.01, edge_step_rad=0.04),
        obstacles=[SphereObstacle("mid_post", tuple(p_mid), 0.06)],
    )
    assert checker.is_valid(q_left)
    assert checker.is_valid(q_right)
    rep = checker.check_trajectory(np.vstack([q_left, q_right]))
    assert rep.in_collision


def test_scene_visualization_writes_png(tmp_path):
    checker = CollisionChecker(
        obstacles=[BoxObstacle("table_box", (0.20, -0.04, 0.0), (0.26, 0.04, 0.14))]
    )
    out = tmp_path / "scene.png"
    traj = np.linspace(np.zeros(N_JOINTS), START_Q, 10)
    rep = render_scene(checker, START_Q, trajectory=traj, output_path=out, show=False)
    assert out.exists() and out.stat().st_size > 1000
    assert np.isfinite(rep.min_clearance_m)
