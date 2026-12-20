"""Unit and MuJoCo integration tests for Teach & Follow pick-and-place."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulation.mujoco_backend import MujocoBackend  # noqa: E402
from src.collision import CollisionChecker  # noqa: E402
from src.controller import RobotController  # noqa: E402
from src.forward_kinematics import forward_kinematics  # noqa: E402
from src.inverse_kinematics import inverse_kinematics  # noqa: E402
from src.pick_place import PickPlaceRunner, compute_above_pose  # noqa: E402
from src.so101_model import JOINT_LIMITS, START_Q  # noqa: E402
from src.teach_program import (  # noqa: E402
    TaughtPoint,
    TeachProgram,
    list_programs,
    make_floor_only_config,
)


def test_teach_program_save_load_roundtrip(tmp_path):
    prog = TeachProgram(
        name="Lab Cube Sort",
        points=[
            TaughtPoint("p1", "Pick A", "pick", START_Q.tolist(), [0.3, 0.0, 0.1], gripper_pct=15, grip_strength_pct=70),
            TaughtPoint("p2", "Drop B", "drop", START_Q.tolist(), [0.25, 0.1, 0.1], open_pct=90, clearance_m=0.08),
        ],
        loops=2,
        return_to_base=True,
    )
    saved = prog.save(tmp_path)
    assert saved.exists()
    assert list_programs(tmp_path) == ["Lab_Cube_Sort"]
    loaded = TeachProgram.load("Lab Cube Sort", tmp_path)
    assert loaded.name == prog.name
    assert loaded.loops == 2
    assert len(loaded.points) == 2
    assert loaded.points[0].grip_strength_pct == 70.0
    assert np.allclose(loaded.points[0].q_rad, START_Q)


def test_compute_above_pose_full_configuration_space():
    cfg = make_floor_only_config(floor_z_m=0.0)
    col = CollisionChecker(cfg.collision)

    # Low tabletop pose solved via IK at z = 35 mm.
    sol_low = inverse_kinematics(np.array([0.28, 0.0, 0.035]), np.array([0.0, 0.5, 0.6, 0.3, 0.0]))
    assert sol_low.converged

    poses = {
        "low_tabletop": sol_low.q,
        "left_pan_95": np.array([np.deg2rad(-95), -0.35, 0.60, -0.25, 0.0]),
        "right_pan_95": np.array([np.deg2rad(95), -0.35, 0.60, -0.25, 0.0]),
        "far_reach": np.array([0.1, 0.35, 0.05, -0.30, 0.0]),
        "high_dome": np.array([0.0, -1.0, 0.45, -0.15, 0.0]),
        "wrist_roll_90": np.array([0.25, -0.20, 0.55, -0.15, np.deg2rad(90)]),
    }
    for label, q in poses.items():
        q_above, dz_m, strategy = compute_above_pose(q, 0.07, col, JOINT_LIMITS)
        assert dz_m > 0.008, f"{label} did not lift upward (dz={dz_m})"
        assert col.is_valid(q_above), f"{label} above pose failed collision ({strategy})"
        assert forward_kinematics(q_above)[2, 3] > forward_kinematics(q)[2, 3] + 0.008


def test_pick_drop_base_cycle_opposite_sides_mujoco():
    cfg = make_floor_only_config(floor_z_m=0.0, loop_hz=50.0)
    backend = MujocoBackend(START_Q, dt=1.0 / 50.0)
    ctrl = RobotController(backend, cfg, realtime=False)
    runner = PickPlaceRunner(ctrl)

    q_pick = np.array([np.deg2rad(-80), -0.15, 0.65, -0.35, 0.0])
    q_drop = np.array([np.deg2rad(80), -0.15, 0.65, -0.35, 0.0])
    prog = TeachProgram(
        name="opposite_sides",
        base_q_rad=START_Q.tolist(),
        speed_scale=1.0,
        return_to_base=True,
        loops=1,
        points=[
            TaughtPoint(
                "pk", "Pick Left", "pick", q_pick.tolist(), forward_kinematics(q_pick)[:3, 3].tolist(),
                gripper_pct=15.0, grip_strength_pct=65.0, open_pct=85.0, clearance_m=0.06, dwell_s=0.0,
            ),
            TaughtPoint(
                "dp", "Drop Right", "drop", q_drop.tolist(), forward_kinematics(q_drop)[:3, 3].tolist(),
                gripper_pct=15.0, grip_strength_pct=65.0, open_pct=85.0, clearance_m=0.06, dwell_s=0.0,
            ),
        ],
    )

    preview = runner.preview_program(prog)
    assert preview["ready"] is True

    grip_events: list[tuple[float, float | None]] = []
    orig_set_gripper = backend.set_gripper

    def spy_gripper(value: float, *, strength_pct: float | None = None) -> None:
        grip_events.append((value, strength_pct))
        orig_set_gripper(value, strength_pct=strength_pct)

    backend.set_gripper = spy_gripper  # type: ignore[method-assign]

    steps: list[str] = []
    res = runner.execute_program(prog, on_step=steps.append)
    assert res.success, f"Pick-drop failed: {res.message} | steps={steps}"
    assert [g[0] for g in grip_events] == [85.0, 15.0, 85.0]
    assert grip_events[1][1] == 65.0

    # Verify top-down approach and upward lift occurred for both Pick and Drop, followed by Base return.
    assert any("Pick Left: descending vertically" in s for s in steps)
    assert any("Pick Left: lifting vertically" in s for s in steps)
    assert any("Drop Right: descending vertically" in s for s in steps)
    assert any("Drop Right: lifting vertically" in s for s in steps)
    assert any("Returning to Base" in s for s in steps)
    assert np.allclose(backend.data.qpos[backend.qadr], START_Q, atol=0.08)


def test_elevated_floor_z_allows_above_pose():
    cfg = make_floor_only_config(floor_z_m=0.05)
    col = CollisionChecker(cfg.collision)
    q_above, dz_m, strategy = compute_above_pose(START_Q, 0.07, col, JOINT_LIMITS)
    assert dz_m > 0.05, f"Expected full clearance at elevated floor_z=50mm, got {dz_m} ({strategy})"
    assert col.is_valid(q_above)


def test_vertical_pick_drop_zero_dip_and_pitch_preservation_hw_limits():
    from src.pick_place import build_vertical_path
    from src.trajectory import TrajectoryGenerator

    # Realistic miqi_bot hardware joint limits (wrist_flex reaches 108.6 deg, past URDF 95 deg).
    hw_lims = np.deg2rad([
        [-119.2, 119.2],
        [-103.6, 103.6],
        [-96.8, 96.8],
        [-108.6, 108.6],
        [-179.5, 179.5],
    ])
    cfg = make_floor_only_config(floor_z_m=0.0, loop_hz=100.0)
    col = CollisionChecker(cfg.collision)
    gen = TrajectoryGenerator(cfg.trajectory, collision_checker=col, joint_limits=hw_lims)

    cases = [
        ("Pick 1", np.array([-0.7027347669568377, 0.6636087046044374, -0.9397926741507928, 1.901833501403931, -0.1189125424435697]), False),
        ("Drop 1", np.array([0.9052696779574985, 0.6574712830589629, -0.947464451082636, 1.8956960798584563, -0.11584383167083243]), False),
        ("Pick 2", np.array([0.9313537195257654, 0.5224480090585224, -0.6344559522634332, 1.6210464656984696, 0.06214139314792997]), True),
        ("Drop 2", np.array([-0.6935286346386259, 0.3950965119899252, -0.404302644308137, 1.6195121103121008, -0.040660417738769]), True),
    ]
    for label, q_raw, check_box_pitch in cases:
        q_t = np.clip(q_raw, hw_lims[:, 0] + 1e-3, hw_lims[:, 1] - 1e-3)
        p_t = forward_kinematics(q_t)[:3, 3]
        pitch_t = float(q_t[1] + q_t[2] + q_t[3])

        q_ab, dz_m, strat = compute_above_pose(q_t, 0.07, col, hw_lims)
        assert strat.startswith("vertical_pitch_ik"), f"{label}: unexpected strategy {strat}"
        assert dz_m >= 0.065, f"{label}: expected ~70mm clearance, got {dz_m*1000:.1f}mm"

        for lock, path in (
            ("down", build_vertical_path(q_ab, q_t, joint_limits=hw_lims, lock_pitch_to="end")),
            ("up", build_vertical_path(q_t, q_ab, joint_limits=hw_lims, lock_pitch_to="start")),
        ):
            traj = gen.from_joint_path(path, speed_scale=0.55)
            pts = traj.cartesian_positions
            z_min = float(np.min(pts[:, 2]))
            xy_drift = float(np.max(np.linalg.norm(pts[:, :2] - p_t[None, :2], axis=1)))
            assert z_min >= float(p_t[2]) - 0.0005, (
                f"{label} {lock}: dipped {(float(p_t[2]) - z_min)*1000:.2f} mm below target!"
            )
            assert xy_drift < 0.001, f"{label} {lock}: XY drift {xy_drift*1000:.2f} mm >= 1.0 mm!"
            if check_box_pitch:
                near_obj = pts[:, 2] <= float(p_t[2]) + 0.030
                pitches = traj.positions[near_obj, 1] + traj.positions[near_obj, 2] + traj.positions[near_obj, 3]
                max_pitch_err_deg = float(np.rad2deg(np.max(np.abs(pitches - pitch_t))))
                assert max_pitch_err_deg < 2.0, (
                    f"{label} {lock}: gripper tilted {max_pitch_err_deg:.2f} deg within +30 mm of object!"
                )
