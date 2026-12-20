"""Flask API lifecycle tests for the SO-101 Teach & Follow web app."""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from web.app import create_app  # noqa: E402
from web.robot_service import RobotService  # noqa: E402


def test_web_app_sim_teach_record_save_load_run(tmp_path):
    svc = RobotService(programs_dir=tmp_path)
    app = create_app(svc)
    client = app.test_client()

    # Landing page loads offline cleanly.
    page = client.get("/")
    assert page.status_code == 200
    assert b"SO-101 Teach &amp; Follow" in page.data

    # Connect in MuJoCo Sim mode.
    r = client.post("/api/connect", json={"mode": "sim"})
    assert r.status_code == 200 and r.get_json()["ok"]
    st = r.get_json()["state"]
    assert st["connected"] and st["mode"] == "sim" and len(st["links"]) == 6

    # Enter Teach Mode, pose arm for Pick and Drop, record both.
    assert client.post("/api/teach-mode", json={"enabled": True}).get_json()["state"]["teach_mode"] is True

    assert client.post("/api/manual-pose", json={"q_deg": [-35, -10, 35, -20, 0], "gripper_pct": 85}).get_json()["ok"]
    r_pick = client.post("/api/program/points", json={
        "kind": "pick", "name": "Pick A", "gripper_pct": 18, "grip_strength_pct": 65,
        "open_pct": 85, "clearance_mm": 60, "dwell_s": 0.0,
    })
    assert r_pick.status_code == 200 and r_pick.get_json()["point"]["kind"] == "pick"

    assert client.post("/api/manual-pose", json={"q_deg": [35, -10, 35, -20, 0], "gripper_pct": 18}).get_json()["ok"]
    r_drop = client.post("/api/program/points", json={
        "kind": "drop", "name": "Drop B", "gripper_pct": 18, "grip_strength_pct": 65,
        "open_pct": 85, "clearance_mm": 60, "dwell_s": 0.0,
    })
    assert r_drop.status_code == 200 and r_drop.get_json()["point"]["kind"] == "drop"

    # Re-engage torque before preview & execution.
    assert client.post("/api/teach-mode", json={"enabled": False}).get_json()["state"]["teach_mode"] is False

    # Validate sequence.
    prev = client.post("/api/program/preview").get_json()
    assert prev["ok"] and prev["preview"]["ready"] is True

    # Save & reload program.
    assert client.post("/api/programs/save", json={"name": "web_test_prog"}).get_json()["ok"]
    assert "web_test_prog" in client.get("/api/programs").get_json()["programs"]
    assert client.post("/api/programs/load", json={"name": "web_test_prog"}).get_json()["ok"]

    # Run sequence in background thread and wait for completion.
    assert client.post("/api/program/run").get_json()["ok"]
    deadline = time.time() + 15.0
    while time.time() < deadline:
        cur = client.get("/api/state").get_json()["state"]
        if not cur["busy"]:
            break
        time.sleep(0.05)
    assert not cur["busy"]
    assert any("Sequence completed." in row["message"] for row in cur["logs"])

    # Clean disconnect.
    disc = client.post("/api/disconnect").get_json()
    assert disc["ok"] and not disc["state"]["connected"]


def test_web_app_unfolds_from_folded_rest_and_handles_rapid_teach_jump(tmp_path):
    import numpy as np

    svc = RobotService(programs_dir=tmp_path)
    app = create_app(svc)
    client = app.test_client()

    def wait_idle(timeout_s: float = 15.0) -> dict:
        deadline = time.time() + timeout_s
        cur = {}
        while time.time() < deadline:
            cur = client.get("/api/state").get_json()["state"]
            if not cur["busy"]:
                return cur
            time.sleep(0.05)
        raise AssertionError("Worker thread did not finish in time.")

    assert client.post("/api/connect", json={"mode": "sim"}).get_json()["ok"]

    # Place simulated arm at the exact folded physical rest pose (outside URDF defaults).
    rest_rad = np.deg2rad([-0.8, -102.5, 96.4, -109.0, 108.5])
    svc.backend.data.qpos[svc.backend.qadr] = rest_rad
    svc.backend.data.ctrl[svc.backend.act_ids] = rest_rad
    svc.ctrl.estimator.reset()

    # Move joints should auto-unfold and succeed without limit errors.
    assert client.post("/api/move/joints", json={"q_deg": [0, -25, 35, -20, 10]}).get_json()["ok"]
    cur = wait_idle()
    assert any("Unfolding arm" in row["message"] for row in cur["logs"])
    assert not any("violates joint limits" in row["message"] for row in cur["logs"])

    # Move cartesian from folded pose should also auto-unfold cleanly.
    svc.backend.data.qpos[svc.backend.qadr] = rest_rad
    svc.ctrl.estimator.reset()
    assert client.post("/api/move/cartesian", json={"xyz_mm": [300, 0, 200]}).get_json()["ok"]
    cur = wait_idle()
    assert any("Move XYZ: Completed" in row["message"] for row in cur["logs"])

    # Rapid +60 deg jump in Teach Mode followed immediately by Pick/Drop sequence.
    assert client.post("/api/teach-mode", json={"enabled": True}).get_json()["ok"]
    assert client.post("/api/manual-pose", json={"q_deg": [-60, -15, 35, -15, 0], "gripper_pct": 85}).get_json()["ok"]
    assert client.post("/api/program/points", json={
        "kind": "pick", "name": "Pick Jump", "gripper_pct": 15, "grip_strength_pct": 60,
        "open_pct": 85, "clearance_mm": 60, "dwell_s": 0.0,
    }).get_json()["ok"]
    assert client.post("/api/manual-pose", json={"q_deg": [0, -15, 35, -15, 0], "gripper_pct": 15}).get_json()["ok"]
    assert client.post("/api/program/points", json={
        "kind": "drop", "name": "Drop Jump", "gripper_pct": 15, "grip_strength_pct": 60,
        "open_pct": 85, "clearance_mm": 60, "dwell_s": 0.0,
    }).get_json()["ok"]
    assert client.post("/api/teach-mode", json={"enabled": False}).get_json()["ok"]

    assert client.post("/api/program/run").get_json()["ok"]
    cur = wait_idle()
    assert any("Sequence completed." in row["message"] for row in cur["logs"])
    assert not any("violates joint limits" in row["message"] for row in cur["logs"])

    assert client.post("/api/disconnect").get_json()["ok"]


def test_web_app_3d_scene_stl_and_live_gripper_jaw(tmp_path):
    import numpy as np

    svc = RobotService(programs_dir=tmp_path)
    app = create_app(svc)
    client = app.test_client()

    # Scene endpoint returns all 7 CAD bodies (including moving jaw) and 3D dome.
    r_scene = client.get("/api/model/scene?floor_z_m=0.0")
    assert r_scene.status_code == 200
    scene = r_scene.get_json()["scene"]
    bodies = {g["body"] for g in scene["geoms"]}
    for expected in ("base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1"):
        assert expected in bodies
    assert len(scene["dome"]["surface_positions"]) > 300
    assert len(scene["dome"]["wire_lines"]) > 100

    # Valid STL streams binary bytes; traversal attempts are rejected with 404.
    r_stl = client.get("/api/model/stl/moving_jaw_so101_v1.stl")
    assert r_stl.status_code == 200 and len(r_stl.data) > 1000
    assert client.get("/api/model/stl/../../README.md").status_code == 404
    assert client.get("/api/model/stl/nonexistent.stl").status_code == 404

    # Live state includes all 7 body poses even before connect, and moving gripper moves the jaw!
    st0 = client.get("/api/state").get_json()["state"]
    assert "moving_jaw_so101_v1" in st0["body_poses"] and "ee_pose" in st0

    assert client.post("/api/connect", json={"mode": "sim"}).get_json()["ok"]
    assert client.post("/api/teach-mode", json={"enabled": True}).get_json()["ok"]
    s_open = client.post("/api/manual-pose", json={"q_deg": [0, -20, 35, -15, 0], "gripper_pct": 95}).get_json()["state"]
    s_closed = client.post("/api/manual-pose", json={"q_deg": [0, -20, 35, -15, 0], "gripper_pct": 5}).get_json()["state"]
    q_open = np.asarray(s_open["body_poses"]["moving_jaw_so101_v1"]["quat"])
    q_closed = np.asarray(s_closed["body_poses"]["moving_jaw_so101_v1"]["quat"])
    assert np.linalg.norm(q_open - q_closed) > 0.1
    assert client.post("/api/disconnect").get_json()["ok"]


def test_web_app_busy_guards_and_nonblocking_state_json(tmp_path):
    import json

    import numpy as np
    import pytest

    svc = RobotService(programs_dir=tmp_path)
    app = create_app(svc)
    client = app.test_client()

    assert client.post("/api/connect", json={"mode": "sim"}).get_json()["ok"]

    # Move away from START_Q so we can confirm get_state() does NOT snap back to START_Q.
    moved_deg = [25.0, -15.0, 30.0, -10.0, 10.0]
    assert client.post("/api/teach-mode", json={"enabled": True}).get_json()["ok"]
    assert client.post("/api/manual-pose", json={"q_deg": moved_deg, "gripper_pct": 50}).get_json()["ok"]
    assert client.post("/api/teach-mode", json={"enabled": False}).get_json()["ok"]

    # Simulate an active background worker and reset estimator (mimicking unfold/dwell reset).
    svc.busy = True
    svc.active_task = "Test Move"
    svc.ctrl.estimator.reset()
    try:
        # Busy guards must reject before touching backend telemetry.
        with pytest.raises(RuntimeError, match="Busy"):
            svc.jog_cartesian([10.0, 0.0, 0.0])
        with pytest.raises(RuntimeError, match="Busy"):
            svc.record_point({"kind": "pick"})
        with pytest.raises(RuntimeError, match="Busy"):
            svc.set_base_here()

        # get_state() must retain _last_valid_state and produce strict JSON (no NaN/Inf).
        st = svc.get_state()
        assert st["busy"] is True
        assert "q_deg" in st
        assert np.allclose(st["q_deg"], moved_deg, atol=0.5)
        json.dumps(st, allow_nan=False)
    finally:
        svc.busy = False
        svc.active_task = ""

    # Even after a simulated comm failure (NaN voltage/temp), JSON must remain strictly valid.
    svc.backend.set_comm_drop(0.0, 1e9)
    st_fail = client.get("/api/state").get_json()["state"]
    assert st_fail["is_valid"] is False
    json.dumps(st_fail, allow_nan=False)
    assert all(v is None for v in st_fail["voltage_v"])
    assert all(t is None for t in st_fail["temp_c"])

    assert client.post("/api/disconnect").get_json()["ok"]


def test_web_app_move_cartesian_latency_budget(tmp_path):
    import time

    import numpy as np

    svc = RobotService(programs_dir=tmp_path)
    st = svc.connect(mode="sim")
    ctrl = svc.ctrl
    target = (np.array(st["ee_xyz_mm"]) + np.array([40.0, 20.0, 10.0])) / 1000.0

    t0 = time.perf_counter()
    res = ctrl.move_cartesian(target, hold_s=0.08)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res.success, res.message
    assert elapsed_ms < 250.0, f"Expected fast sim move_cartesian (<250 ms), got {elapsed_ms:.1f} ms"
    svc.disconnect()


def test_web_app_go_base_handles_tucked_base_and_set_base_validates(tmp_path):
    import numpy as np

    svc = RobotService(programs_dir=tmp_path)
    app = create_app(svc)
    client = app.test_client()

    def wait_idle(timeout_s: float = 10.0) -> dict:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            cur = client.get("/api/state").get_json()["state"]
            if not cur["busy"]:
                return cur
            time.sleep(0.05)
        raise AssertionError("Worker did not finish in time.")

    assert client.post("/api/connect", json={"mode": "sim"}).get_json()["ok"]

    # set_base_here must reject a folded pose violating ('shoulder', 'lower_arm') margin.
    tucked = np.deg2rad([0.0, -90.0, 95.0, -60.0, 0.0])
    assert client.post("/api/teach-mode", json={"enabled": True}).get_json()["ok"]
    assert client.post("/api/manual-pose", json={"q_deg": np.rad2deg(tucked).tolist()}).get_json()["ok"]
    r_bad = client.post("/api/program/base")
    assert r_bad.status_code == 400
    assert "shoulder" in r_bad.get_json()["error"] and "lower_arm" in r_bad.get_json()["error"]
    assert client.post("/api/teach-mode", json={"enabled": False}).get_json()["ok"]

    # Even if a tucked base_q_rad was loaded from disk, go_to_base must relax cleanly & succeed.
    svc.program.base_q_rad = tucked.tolist()
    r_go = client.post("/api/base/go")
    assert r_go.status_code == 200 and r_go.get_json()["ok"]
    cur = wait_idle()
    assert any("nearest safe base pose" in row["message"] for row in cur["logs"])
    assert any("Go Base: Completed" in row["message"] or "Go Base: Already at target." in row["message"] for row in cur["logs"])
    assert not any("violates collision safety margin" in row["message"] for row in cur["logs"])

    assert client.post("/api/disconnect").get_json()["ok"]


def test_web_app_continuous_jog_start_heartbeat_stop(tmp_path):
    svc = RobotService(programs_dir=tmp_path)
    app = create_app(svc)
    client = app.test_client()

    st0 = client.post("/api/connect", json={"mode": "sim"}).get_json()["state"]
    z0 = st0["ee_xyz_mm"][2]

    r_start = client.post("/api/jog/start", json={"direction": [0, 0, 1]})
    assert r_start.status_code == 200 and r_start.get_json()["ok"]

    for _ in range(4):
        time.sleep(0.08)
        assert client.post("/api/jog/heartbeat").get_json()["ok"]

    r_stop = client.post("/api/jog/stop")
    assert r_stop.status_code == 200 and r_stop.get_json()["ok"]

    deadline = time.time() + 5.0
    st1 = st0
    while time.time() < deadline:
        st1 = client.get("/api/state").get_json()["state"]
        if not st1["busy"]:
            break
        time.sleep(0.03)
    assert not st1["busy"]
    assert st1["ee_xyz_mm"][2] > z0 + 5.0, f"Expected +Z continuous jog motion from {z0:.1f} mm, got {st1['ee_xyz_mm'][2]:.1f} mm"

    assert client.post("/api/disconnect").get_json()["ok"]


def test_web_app_teach_mode_records_live_gripper_pct(tmp_path):
    svc = RobotService(programs_dir=tmp_path)
    app = create_app(svc)
    client = app.test_client()

    assert client.post("/api/connect", json={"mode": "sim"}).get_json()["ok"]
    assert client.post("/api/teach-mode", json={"enabled": True}).get_json()["ok"]
    assert client.post("/api/manual-pose", json={"q_deg": [0, -20, 35, -15, 0], "gripper_pct": 42}).get_json()["ok"]

    # Explicit null records live measured gripper position.
    r1 = client.post("/api/program/points", json={"kind": "pick", "name": "Live Null", "gripper_pct": None})
    assert r1.status_code == 200
    assert abs(r1.get_json()["point"]["gripper_pct"] - 42.0) < 0.5

    # Omitting gripper_pct also records live measured gripper position.
    assert client.post("/api/manual-pose", json={"q_deg": [0, -20, 35, -15, 0], "gripper_pct": 27}).get_json()["ok"]
    r2 = client.post("/api/program/points", json={"kind": "pick", "name": "Live Omitted"})
    assert r2.status_code == 200
    assert abs(r2.get_json()["point"]["gripper_pct"] - 27.0) < 0.5

    # Log includes the recorded gripper percentage.
    logs = client.get("/api/state").get_json()["state"]["logs"]
    assert any("grip 42%" in row["message"] for row in logs)
    assert any("grip 27%" in row["message"] for row in logs)

    assert client.post("/api/disconnect").get_json()["ok"]


def test_web_app_goto_point_at_joint_limit_boundary(tmp_path):
    import numpy as np

    from src.forward_kinematics import forward_kinematics
    from src.teach_program import TaughtPoint

    svc = RobotService(programs_dir=tmp_path)
    app = create_app(svc)
    client = app.test_client()

    assert client.post("/api/connect", json={"mode": "sim"}).get_json()["ok"]

    # Create a point sitting ~1 deg past the shoulder_pan joint limit (simulating free-drive overshoot).
    q_over = svc.ctrl.joint_limits[:, 0].copy()
    q_over[:] = np.array([svc.ctrl.joint_limits[0, 1] + np.deg2rad(1.0), -0.25, 0.55, -0.25, 0.0])
    pt = TaughtPoint(
        id="lim1",
        name="Pick 1",
        kind="pick",
        q_rad=q_over.tolist(),
        xyz_m=forward_kinematics(q_over)[:3, 3].tolist(),
        gripper_pct=20.0,
        grip_strength_pct=60.0,
        open_pct=85.0,
        clearance_m=0.06,
        dwell_s=0.0,
    )
    svc.program.points.append(pt)

    # Validate must pass, and GoTo must execute without tripping joint position limits.
    prev = client.post("/api/program/preview").get_json()
    assert prev["ok"] and prev["preview"]["ready"] is True

    r_go = client.post("/api/program/points/lim1/goto")
    assert r_go.status_code == 200 and r_go.get_json()["ok"]

    deadline = time.time() + 15.0
    cur = {}
    while time.time() < deadline:
        cur = client.get("/api/state").get_json()["state"]
        if not cur["busy"]:
            break
        time.sleep(0.05)
    assert not cur["busy"]
    assert not any("exceed configured joint position limits" in row["message"] for row in cur["logs"])
    assert any("GoTo 'Pick 1': Completed" in row["message"] for row in cur["logs"])

    assert client.post("/api/disconnect").get_json()["ok"]


def test_feetech_set_gripper_uses_sync_write_and_clears_overload_on_open():
    from hardware.bus_interface import FeetechBusBackend

    calls: list[tuple[str, str, dict, bool]] = []

    class _StubBus:
        def write(self, *args, **kwargs):
            raise AssertionError(f"unicast bus.write must not be called: {args} {kwargs}")

        def sync_write(self, register, values, normalize=True, num_retry=0):
            calls.append(("sync_write", register, dict(values), bool(normalize)))

    backend = FeetechBusBackend.__new__(FeetechBusBackend)
    backend.bus = _StubBus()
    backend._last_gripper_cmd = None

    # First call (opening to 85%): must clear overload, set torque limit, command goal, re-enable torque.
    backend.set_gripper(85.0, strength_pct=50.0)
    assert calls == [
        ("sync_write", "Torque_Enable", {"gripper": 0}, False),
        ("sync_write", "Torque_Limit", {"gripper": 250}, False),
        ("sync_write", "Goal_Position", {"gripper": 85.0}, True),
        ("sync_write", "Torque_Enable", {"gripper": 1}, False),
    ]

    # Closing to 18%: must NOT drop torque (no Torque_Enable=0), still uses sync_write.
    calls.clear()
    backend.set_gripper(18.0, strength_pct=60.0)
    assert calls == [
        ("sync_write", "Torque_Limit", {"gripper": 300}, False),
        ("sync_write", "Goal_Position", {"gripper": 18.0}, True),
        ("sync_write", "Torque_Enable", {"gripper": 1}, False),
    ]

    # Re-opening to 85% after closing: must clear overload again via Torque_Enable=0 first.
    calls.clear()
    backend.set_gripper(85.0, strength_pct=50.0)
    assert calls == [
        ("sync_write", "Torque_Enable", {"gripper": 0}, False),
        ("sync_write", "Torque_Limit", {"gripper": 250}, False),
        ("sync_write", "Goal_Position", {"gripper": 85.0}, True),
        ("sync_write", "Torque_Enable", {"gripper": 1}, False),
    ]
