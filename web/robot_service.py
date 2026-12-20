"""Thread-safe service layer bridging the Flask API to RobotController & PickPlaceRunner."""
from __future__ import annotations

import math
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.collision import build_link_capsules
from src.compensation import CompensationProfile, GravityCompensationFeedforward
from src.controller import RobotController
from src.dynamics import SO101Dynamics
from src.forward_kinematics import forward_kinematics, forward_kinematics_pose
from src.inverse_kinematics import inverse_kinematics
from src.motion_profiles import quintic_blend
from src.pick_place import PickPlaceRunner, compute_above_pose, resolve_safe_joint_target
from src.so101_model import JOINT_LIMITS, JOINT_NAMES, N_JOINTS, START_Q
from src.state_estimator import RobotState, model_radians_to_degrees
from src.teach_program import (
    DEFAULT_PROGRAMS_DIR,
    TaughtPoint,
    TeachProgram,
    list_programs,
    make_floor_only_config,
)
from web.robot_mesh import BODY_LABELS, BODY_ORDER, SO101VisualKinematics

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COMPENSATION_PATH = ROOT / "config" / "miqi_bot.compensation.json"


def _finite_float(val: Any, digits: int = 2) -> float | None:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return round(f, digits) if math.isfinite(f) else None


def _finite_list(vals: Any, digits: int = 2) -> list[float | None]:
    return [_finite_float(v, digits) for v in vals]


class RobotService:
    """Manages connection lifecycle, Teach Mode, live telemetry, and background sequences."""

    def __init__(self, programs_dir: Path = DEFAULT_PROGRAMS_DIR) -> None:
        self.programs_dir = Path(programs_dir)
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._logs: deque[dict[str, str]] = deque(maxlen=120)

        self.mode: str = "disconnected"  # "disconnected" | "sim" | "hardware"
        self.port: str = ""
        self.robot_id: str = ""
        self.teach_mode: bool = False
        self.busy: bool = False
        self._connecting: bool = False
        self.active_task: str = ""
        self.gripper_pct: float = 85.0
        self.grip_strength_pct: float = 60.0

        self.backend: Any = None
        self.ctrl: RobotController | None = None
        self.runner: PickPlaceRunner | None = None
        self.program = TeachProgram()
        self._above_cache: dict[str, list[float]] = {}
        self._last_valid_state: RobotState | None = None
        self._last_read_ts: float = 0.0
        self._saved_programs_cache: list[str] | None = None
        self._saved_programs_ts: float = 0.0
        self._jog_heartbeat_ts: float = 0.0
        self.visuals = SO101VisualKinematics()

    def get_scene_model(self, floor_z_m: float | None = None) -> dict[str, Any]:
        """Return official SO-101 visual mesh manifest and 3D configuration-space dome."""
        with self._lock:
            lims = self.ctrl.joint_limits if self.ctrl is not None else JOINT_LIMITS
            fz = self.program.floor_z_m if floor_z_m is None else float(floor_z_m)
        return {
            "geoms": self.visuals.geoms,
            "dome": self.visuals.compute_workspace_dome(lims, floor_z_m=fz),
            "body_labels": BODY_LABELS,
            "body_order": list(BODY_ORDER),
        }

    def _log(self, message: str, level: str = "info") -> None:
        stamp = time.strftime("%H:%M:%S")
        with self._lock:
            self._logs.append({"time": stamp, "level": level, "message": message})

    def _require_connected(self) -> tuple[RobotController, PickPlaceRunner]:
        if self.ctrl is None or self.runner is None or self.backend is None:
            raise RuntimeError("Robot is not connected.")
        return self.ctrl, self.runner

    def _refresh_above_cache(self) -> None:
        cache: dict[str, list[float]] = {}
        if self.ctrl is not None:
            for pt in self.program.points:
                if pt.kind in ("pick", "drop"):
                    try:
                        q_above, _, _ = compute_above_pose(
                            np.asarray(pt.q_rad, dtype=float),
                            pt.clearance_m,
                            self.ctrl.collision,
                            self.ctrl.joint_limits,
                        )
                        cache[pt.id] = [float(v) for v in forward_kinematics(q_above)[:3, 3]]
                    except ValueError:
                        pass
        self._above_cache = cache

    def connect(
        self,
        *,
        mode: str = "sim",
        port: str = "COM10",
        robot_id: str = "miqi_bot",
        use_compensation: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            if self.busy:
                raise RuntimeError("Cannot reconnect while motion is active.")
            if self._connecting:
                raise RuntimeError("Connection already in progress.")
            if self.backend is not None:
                self.disconnect()
            self._connecting = True
            floor_z_m = self.program.floor_z_m

        backend: Any = None
        try:
            cfg = make_floor_only_config(floor_z_m=floor_z_m, loop_hz=100.0 if mode == "hardware" else 50.0)
            dynamics = SO101Dynamics(cfg.dynamics)
            ff = None
            joint_limits = JOINT_LIMITS.copy()

            if mode == "sim":
                from simulation.mujoco_backend import MujocoBackend

                backend = MujocoBackend(START_Q, dt=1.0 / cfg.feedback.loop_hz)
                if use_compensation and DEFAULT_COMPENSATION_PATH.exists():
                    ff = GravityCompensationFeedforward(dynamics, CompensationProfile.load(DEFAULT_COMPENSATION_PATH), enabled=True)
                realtime = False
            elif mode == "hardware":
                from hardware.bus_interface import FeetechBusBackend

                profile = (
                    CompensationProfile.load(DEFAULT_COMPENSATION_PATH)
                    if (use_compensation and DEFAULT_COMPENSATION_PATH.exists())
                    else None
                )
                backend = FeetechBusBackend(port, robot_id, p_gain=32, servo_acceleration=0, safety_margin_deg=0.5)
                backend.connect()
                cal_rad = backend.calibrated_limits_rad()
                joint_limits = np.column_stack([
                    np.maximum(-np.pi, cal_rad[:, 0]),
                    np.minimum(np.pi, cal_rad[:, 1]),
                ])
                if profile is not None:
                    ff = GravityCompensationFeedforward(dynamics, profile, enabled=True)
                realtime = True
            else:
                raise ValueError(f"Unsupported mode: {mode!r}. Use 'sim' or 'hardware'.")

            ctrl = RobotController(
                backend, cfg, dynamics=dynamics, compensation=ff, joint_limits=joint_limits, realtime=realtime
            )
            ctrl.collision.clear_obstacles()
            runner = PickPlaceRunner(ctrl)
            state = ctrl.read_state()

            with self._lock:
                self.backend = backend
                self.ctrl = ctrl
                self.runner = runner
                self.mode = mode
                self.port = port if mode == "hardware" else ""
                self.robot_id = robot_id if mode == "hardware" else "sim_so101"
                self.teach_mode = False
                self._last_valid_state = state if state.is_valid else None
                self._last_read_ts = time.perf_counter()
                self.gripper_pct = round(state.gripper_measured * 100.0, 1)
                self._refresh_above_cache()
                self._log(f"Connected ({mode}{' @ ' + port if mode == 'hardware' else ''}).")
                self._connecting = False
                return self._build_state_locked(state)
        except Exception:
            if backend is not None:
                try:
                    backend.disconnect(disable_torque=False)
                except Exception:  # noqa: BLE001
                    pass
            with self._lock:
                self._connecting = False
            raise

    def disconnect(self) -> dict[str, Any]:
        self.stop()
        with self._lock:
            if self.backend is not None:
                try:
                    self.backend.disconnect(disable_torque=(self.mode == "hardware" and self.teach_mode))
                except Exception as exc:  # noqa: BLE001
                    self._log(f"Disconnect warning: {exc}", "warn")
            self.backend = self.ctrl = self.runner = None
            self.mode = "disconnected"
            self.teach_mode = False
            self.busy = False
            self._connecting = False
            self.active_task = ""
            self._last_valid_state = None
            self._last_read_ts = 0.0
            self._log("Disconnected.")
            return self.get_state()

    def _start_task(self, name: str, fn: Callable[[], None]) -> None:
        with self._lock:
            self._require_connected()
            if self.busy:
                raise RuntimeError(f"Busy executing '{self.active_task}'. Press STOP first.")
            if self.teach_mode:
                raise RuntimeError("Disable Teach Mode (re-enable torque) before commanding motion.")
            self._stop_event.clear()
            self.busy = True
            self.active_task = name

        def wrapper() -> None:
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                self._log(f"{name} error: {exc}", "error")
            finally:
                with self._lock:
                    self.busy = False
                    self.active_task = ""

        self._worker = threading.Thread(target=wrapper, daemon=True)
        self._worker.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self.ctrl is not None:
            self.ctrl.cancel()
        if self.busy:
            self._log("Stop requested.", "warn")

    def emergency_stop(self) -> None:
        self.stop()
        worker = self._worker
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=0.15)
        with self._lock:
            if self.backend is not None:
                try:
                    self.backend.disable_torque()
                except Exception as exc:  # noqa: BLE001
                    self._log(f"E-stop error: {exc}", "error")
                self.teach_mode = True
                self._log("EMERGENCY STOP: torque disabled on servos.", "error")

    def recover(self) -> tuple[bool, str]:
        with self._lock:
            ctrl, _ = self._require_connected()
            if self.busy:
                return False, "Cannot recover while busy."
            state = ctrl.read_state()
            ok, msg = ctrl.safety.recover(state)
            self._log(msg, "info" if ok else "warn")
            return ok, msg

    def set_teach_mode(self, enabled: bool) -> dict[str, Any]:
        with self._lock:
            ctrl, _ = self._require_connected()
            if self.busy:
                raise RuntimeError("Stop active motion before toggling Teach Mode.")
            if hasattr(self.backend, "set_teach_mode"):
                self.backend.set_teach_mode(enabled)
            elif enabled:
                self.backend.disable_torque()
            else:
                self.backend.ensure_torque_enabled()
            self.teach_mode = bool(enabled)
            ctrl.estimator.reset()
            ctrl.read_state()
            self._log("Teach Mode ON (free-drive, torque off)." if enabled else "Teach Mode OFF (torque engaged at current pose).")
            return self.get_state()

    def set_gripper(self, value_pct: float, *, strength_pct: float | None = None) -> dict[str, Any]:
        with self._lock:
            ctrl, runner = self._require_connected()
            if self.busy:
                raise RuntimeError("Cannot actuate gripper while busy.")
            if self.teach_mode and self.mode == "hardware":
                raise RuntimeError("Disable Teach Mode to actuate the physical gripper.")
            pct = float(np.clip(value_pct, 0.0, 100.0))
            if strength_pct is not None:
                self.grip_strength_pct = float(np.clip(strength_pct, 10.0, 100.0))
            runner._set_gripper_safe(pct, strength_pct=strength_pct)
            self.gripper_pct = pct
            ctrl.estimator.reset()
            ctrl.read_state()
            self._log(f"Gripper -> {pct:.0f}% (strength {self.grip_strength_pct:.0f}%).")
            return self.get_state()

    def set_manual_pose(self, q_deg: list[float], gripper_pct: float | None = None) -> dict[str, Any]:
        with self._lock:
            ctrl, _ = self._require_connected()
            if self.mode != "sim":
                raise RuntimeError("Direct slider posing is only available in MuJoCo Sim mode.")
            if self.busy:
                raise RuntimeError("Stop active motion first.")
            q_rad = np.clip(np.deg2rad(np.asarray(q_deg, dtype=float)), ctrl.joint_limits[:, 0], ctrl.joint_limits[:, 1])
            self.backend.set_manual_pose(q_rad, gripper_pct=gripper_pct)
            if gripper_pct is not None:
                self.gripper_pct = float(np.clip(gripper_pct, 0.0, 100.0))
            ctrl.estimator.reset()
            ctrl.read_state()
            return self.get_state()

    def _ensure_in_working_space(self, target_q: np.ndarray | None = None) -> None:
        """Smoothly unfold the arm from a folded rest/limit pose into valid working space."""
        ctrl, _ = self._require_connected()
        ctrl.collision.clear_obstacles()
        ctrl.collision.config.table_z_m = self.program.floor_z_m
        ctrl.safety.config.workspace_z_min_m = self.program.floor_z_m + 0.002

        state = ctrl.read_state()
        if not state.is_valid:
            ctrl.estimator.reset()
            state = ctrl.read_state()
        if state.is_valid:
            self._last_valid_state = state
        q_cur = state.q_measured if state.is_valid else state.q_estimated
        lo, hi = ctrl.joint_limits[:, 0], ctrl.joint_limits[:, 1]
        in_lims = bool(np.all(q_cur >= lo + 1e-4) and np.all(q_cur <= hi - 1e-4))
        col_ok = in_lims and ctrl.collision.is_valid(q_cur)
        if in_lims and col_ok:
            return

        # Choose a valid destination pose.
        candidates = []
        if target_q is not None:
            candidates.append(np.asarray(target_q, dtype=float).reshape(N_JOINTS))
        candidates.append(np.asarray(self.program.base_q_rad, dtype=float).reshape(N_JOINTS))
        candidates.append(START_Q.copy())
        q_safe = START_Q.copy()
        for cand in candidates:
            c = np.clip(cand, lo + 0.02, hi - 0.02)
            if ctrl.collision.is_valid(c):
                q_safe = c
                break

        self._log("Unfolding arm from rest/limit pose to working pose...")
        if self.mode == "hardware":
            from hardware.bus_interface import ARM_LIST
            from hardware.motion import transfer_degrees

            self.backend.ensure_torque_enabled()
            cur_goal = self.backend.bus.sync_read("Goal_Position", ARM_LIST, normalize=True, num_retry=2)
            cur_goal_deg = np.array([cur_goal[n] for n in JOINT_NAMES], dtype=float)
            safe_deg = model_radians_to_degrees(q_safe, self.backend.zero_deg, self.backend.sign)
            transfer_degrees(
                self.backend, cur_goal_deg, safe_deg, "Unfold to safe pose",
                speed_deg_s=60.0, control_hz=100.0, min_time_s=0.8, settle_s=0.15,
                cancel_event=self._stop_event,
                on_tick=lambda k: ctrl.read_state() if k % 10 == 0 else None,
            )
        else:
            steps = 25
            for k in range(1, steps + 1):
                if self._stop_event.is_set():
                    break
                s = float(quintic_blend(k / steps))
                self.backend.send_joint_command(q_cur + s * (q_safe - q_cur))
        ctrl.estimator.reset()
        post = ctrl.read_state()
        if post.is_valid:
            self._last_valid_state = post

    def move_joints(self, q_deg: list[float]) -> None:
        raw_rad = np.deg2rad(np.asarray(q_deg, dtype=float).reshape(N_JOINTS))

        def job() -> None:
            ctrl, runner = self._require_connected()
            lo, hi = ctrl.joint_limits[:, 0], ctrl.joint_limits[:, 1]
            q_rad = np.clip(raw_rad, lo + 1e-3, hi - 1e-3)
            self._ensure_in_working_space(q_rad)
            q_cur = ctrl.read_state().q_estimated
            path = runner.plan_floor_safe_transit(q_cur, q_rad, cancel_event=self._stop_event)
            res = runner._run_path(path, mode="web_move_joints", speed_scale=self.program.speed_scale, cancel=self._stop_event)
            self._log(f"Move joints: {res.message}", "info" if res.success else "warn")

        self._start_task("Move Joints", job)

    def move_cartesian(self, xyz_mm: list[float]) -> None:
        target_m = np.asarray(xyz_mm, dtype=float).reshape(3) / 1000.0

        def job() -> None:
            ctrl, _ = self._require_connected()
            self._ensure_in_working_space()
            ctrl._speed_scale = self.program.speed_scale
            res = ctrl.move_cartesian(target_m, cancel_event=self._stop_event, hold_s=0.08)
            self._log(f"Move XYZ: {res.message}", "info" if res.success else "warn")

        self._start_task("Move Cartesian", job)

    def jog_cartesian(self, delta_mm: list[float]) -> None:
        with self._lock:
            ctrl, _ = self._require_connected()
            if self.busy:
                raise RuntimeError(f"Busy executing '{self.active_task}'. Press STOP first.")
            if self.teach_mode:
                raise RuntimeError("Disable Teach Mode (re-enable torque) before commanding motion.")
            cur = ctrl.read_state().ee_position_m
        target_mm = (cur * 1000.0 + np.asarray(delta_mm, dtype=float).reshape(3)).tolist()
        self.move_cartesian(target_mm)

    def start_continuous_jog(self, direction: list[float]) -> None:
        """Continuously jog the end-effector along ``direction`` until stop or heartbeat timeout."""
        vec = np.asarray(direction, dtype=float).reshape(3)
        norm = float(np.linalg.norm(vec))
        if not np.all(np.isfinite(vec)) or norm < 1e-6:
            raise ValueError("Jog direction must be a finite non-zero 3D vector.")
        d_hat = vec / norm
        axis_idx = int(np.argmax(np.abs(d_hat)))
        label = ("+" if d_hat[axis_idx] >= 0.0 else "-") + ("X", "Y", "Z")[axis_idx]

        def job() -> None:
            ctrl, _ = self._require_connected()
            self._jog_heartbeat_ts = time.perf_counter()
            self._ensure_in_working_space()
            ctrl.backend.ensure_torque_enabled()

            state = ctrl.read_state()
            q_cmd = (state.q_measured if state.is_valid else state.q_estimated).copy()
            p_des = forward_kinematics_pose(q_cmd)[0]
            dt = 0.01 if self.mode == "hardware" else 0.02
            v_m_s = 0.08 * self.program.speed_scale
            next_tick = time.perf_counter()
            lo, hi = ctrl.joint_limits[:, 0], ctrl.joint_limits[:, 1]

            while not self._stop_event.is_set():
                if (time.perf_counter() - self._jog_heartbeat_ts) > 1.5:
                    self._log(f"Jog {label} stopped (heartbeat timeout).", "warn")
                    break
                p_next = p_des + d_hat * (v_m_s * dt)
                ws_ok, ws_msg = ctrl.safety.check_workspace_point(p_next)
                if not ws_ok:
                    self._log(f"Jog {label} stopped at workspace boundary: {ws_msg}", "warn")
                    break
                sol = inverse_kinematics(p_next, q_cmd, position_tol=5e-4, max_iterations=25, joint_limits=ctrl.joint_limits)
                if not sol.converged:
                    self._log(f"Jog {label} stopped: workspace reach limit.", "warn")
                    break
                if np.any(sol.q < lo) or np.any(sol.q > hi):
                    self._log(f"Jog {label} stopped: joint limit reached.", "warn")
                    break
                if float(np.max(np.abs(sol.q - q_cmd))) > 0.08:
                    self._log(f"Jog {label} stopped: near singularity/branch jump.", "warn")
                    break
                if not ctrl.collision.is_valid(sol.q):
                    self._log(f"Jog {label} stopped: collision safety boundary.", "warn")
                    break
                if not ctrl.dynamics.check_torque_feasibility(sol.q).feasible:
                    self._log(f"Jog {label} stopped: torque limit boundary.", "warn")
                    break

                ff_off = (
                    ctrl.compensation.compute_offset(sol.q)[1]
                    if (ctrl.compensation is not None and ctrl.compensation.enabled)
                    else np.zeros(N_JOINTS, dtype=float)
                )
                cmd_q = np.clip(sol.q + ff_off, lo, hi)
                ctrl.backend.send_joint_command(cmd_q)
                q_cmd = sol.q
                p_des = p_next
                cur = ctrl.read_state()
                if cur.is_valid:
                    self._last_valid_state = cur

                next_tick += dt
                sleep_s = next_tick - time.perf_counter()
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
                else:
                    next_tick = time.perf_counter()

        self._start_task(f"Jog {label}", job)

    def heartbeat_jog(self) -> None:
        self._jog_heartbeat_ts = time.perf_counter()

    def stop_continuous_jog(self) -> None:
        self.stop()

    def record_point(self, payload: dict[str, Any]) -> TaughtPoint:
        with self._lock:
            ctrl, _ = self._require_connected()
            if self.busy:
                raise RuntimeError(f"Busy executing '{self.active_task}'. Press STOP first.")
            state = ctrl.read_state()
            lo, hi = ctrl.joint_limits[:, 0], ctrl.joint_limits[:, 1]
            q = np.clip(state.q_measured if state.is_valid else state.q_estimated, lo + 1e-3, hi - 1e-3)
            xyz = forward_kinematics(q)[:3, 3]
            kind = str(payload.get("kind", "pick"))
            count = sum(1 for p in self.program.points if p.kind == kind) + 1
            raw_grip = payload.get("gripper_pct")
            grip_pct = (
                round(float(state.gripper_measured) * 100.0, 1)
                if raw_grip is None
                else float(raw_grip)
            )
            pt = TaughtPoint(
                id=uuid.uuid4().hex[:8],
                name=str(payload.get("name") or f"{kind.title()} {count}"),
                kind=kind,
                q_rad=[float(v) for v in q],
                xyz_m=[float(v) for v in xyz],
                gripper_pct=grip_pct,
                grip_strength_pct=float(payload.get("grip_strength_pct", self.grip_strength_pct)),
                open_pct=float(payload.get("open_pct", self.program.default_open_pct)),
                clearance_m=float(payload.get("clearance_mm", self.program.default_clearance_m * 1000.0)) / 1000.0,
                dwell_s=float(payload.get("dwell_s", 0.4)),
            )
            self.program.points.append(pt)
            self._refresh_above_cache()
            self._log(f"Recorded {pt.kind.upper()} '{pt.name}' at {np.round(xyz * 1000, 1).tolist()} mm (grip {pt.gripper_pct:.0f}%).")
            return pt

    def update_point(self, point_id: str, updates: dict[str, Any]) -> TaughtPoint:
        with self._lock:
            for idx, pt in enumerate(self.program.points):
                if pt.id == point_id:
                    merged = pt.to_dict()
                    for k in ("name", "kind", "gripper_pct", "grip_strength_pct", "open_pct", "dwell_s"):
                        if k in updates:
                            merged[k] = updates[k]
                    if "clearance_mm" in updates:
                        merged["clearance_m"] = float(updates["clearance_mm"]) / 1000.0
                    updated = TaughtPoint.from_dict(merged)
                    self.program.points[idx] = updated
                    self._refresh_above_cache()
                    return updated
            raise KeyError(f"Point '{point_id}' not found.")

    def delete_point(self, point_id: str) -> None:
        with self._lock:
            self.program.points = [p for p in self.program.points if p.id != point_id]
            self._refresh_above_cache()

    def reorder_points(self, ordered_ids: list[str]) -> None:
        with self._lock:
            by_id = {p.id: p for p in self.program.points}
            if len(ordered_ids) != len(by_id) or set(ordered_ids) != set(by_id):
                raise ValueError("ordered_ids must match existing point IDs.")
            self.program.points = [by_id[pid] for pid in ordered_ids]

    def set_base_here(self) -> list[float]:
        with self._lock:
            ctrl, _ = self._require_connected()
            if self.busy:
                raise RuntimeError(f"Busy executing '{self.active_task}'. Press STOP first.")
            state = ctrl.read_state()
            q = state.q_measured if state.is_valid else state.q_estimated
            lo, hi = ctrl.joint_limits[:, 0], ctrl.joint_limits[:, 1]
            if np.any(q < lo - 1e-4) or np.any(q > hi + 1e-4):
                raise ValueError("Cannot set Base here: current pose exceeds joint limits. Unfold the arm slightly and try again.")
            col_rep = ctrl.collision.check_configuration(q)
            if col_rep.violates_margin:
                raise ValueError(
                    f"Cannot set Base here: current pose violates collision safety margin "
                    f"({col_rep.closest_pair}, {col_rep.min_clearance_m * 1000:.1f} mm). "
                    "Unfold/move the arm slightly away from the folded rest pose and try again."
                )
            self.program.base_q_rad = [float(v) for v in q]
            self._log(f"Updated Base pose: {np.round(np.rad2deg(q), 1).tolist()} deg.")
            return self.program.base_q_rad

    def update_program_settings(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if "name" in payload:
                self.program.name = str(payload["name"]).strip() or self.program.name
            if "default_clearance_mm" in payload:
                self.program.default_clearance_m = float(np.clip(float(payload["default_clearance_mm"]) / 1000.0, 0.015, 0.25))
            if "default_open_pct" in payload:
                self.program.default_open_pct = float(np.clip(float(payload["default_open_pct"]), 0.0, 100.0))
            if "speed_scale" in payload:
                self.program.speed_scale = float(np.clip(float(payload["speed_scale"]), 0.15, 1.4))
            if "floor_z_mm" in payload:
                self.program.floor_z_m = float(payload["floor_z_mm"]) / 1000.0
                if self.ctrl is not None:
                    self.ctrl.collision.config.table_z_m = self.program.floor_z_m
                    self.ctrl.safety.config.workspace_z_min_m = self.program.floor_z_m + 0.002
            if "return_to_base" in payload:
                self.program.return_to_base = bool(payload["return_to_base"])
            if "loops" in payload:
                self.program.loops = max(1, int(payload["loops"]))
            self._refresh_above_cache()
            return self.program.to_dict()

    def go_to_base(self) -> None:
        def job() -> None:
            ctrl, runner = self._require_connected()
            self._ensure_in_working_space()
            q_base, relaxed = resolve_safe_joint_target(
                np.asarray(self.program.base_q_rad, dtype=float),
                ctrl.collision,
                ctrl.joint_limits,
            )
            if relaxed:
                self._log("Base pose was tucked inside collision margin; moving to nearest safe base pose.", "warn")
            q_cur = ctrl.read_state().q_estimated
            path = runner.plan_floor_safe_transit(q_cur, q_base, cancel_event=self._stop_event)
            res = runner._run_path(path, mode="web_go_base", speed_scale=self.program.speed_scale, cancel=self._stop_event)
            self._log(f"Go Base: {res.message}", "info" if res.success else "warn")

        self._start_task("Go Base", job)

    def go_to_point(self, point_id: str) -> None:
        pt = next((p for p in self.program.points if p.id == point_id), None)
        if pt is None:
            raise KeyError(f"Point '{point_id}' not found.")

        def job() -> None:
            _, runner = self._require_connected()
            self._ensure_in_working_space(np.asarray(pt.q_rad, dtype=float))
            res = runner.execute_point(
                pt, speed_scale=self.program.speed_scale, floor_z_m=self.program.floor_z_m,
                cancel_event=self._stop_event, on_step=lambda m: self._log(m),
            )
            self._log(f"GoTo '{pt.name}': {res.message}", "info" if res.success else "warn")

        self._start_task(f"GoTo {pt.name}", job)

    def preview_program(self) -> dict[str, Any]:
        with self._lock:
            _, runner = self._require_connected()
            self._refresh_above_cache()
            return runner.preview_program(self.program)

    def run_program(self) -> None:
        snapshot = TeachProgram.from_dict(self.program.to_dict())

        def job() -> None:
            _, runner = self._require_connected()
            self._ensure_in_working_space()
            res = runner.execute_program(snapshot, cancel_event=self._stop_event, on_step=lambda m: self._log(m))
            self._log(f"Run '{snapshot.name}': {res.message}", "info" if res.success else "warn")

        self._start_task(f"Program: {snapshot.name}", job)

    def save_program(self, name: str | None = None) -> Path:
        with self._lock:
            if name:
                self.program.name = name.strip()
            path = self.program.save(self.programs_dir)
            self._saved_programs_cache = None
            self._log(f"Saved program '{path.stem}'.")
            return path

    def load_program(self, name: str) -> dict[str, Any]:
        with self._lock:
            self.program = TeachProgram.load(name, self.programs_dir)
            if self.ctrl is not None:
                self.ctrl.collision.config.table_z_m = self.program.floor_z_m
                self.ctrl.safety.config.workspace_z_min_m = self.program.floor_z_m + 0.002
            self._refresh_above_cache()
            self._log(f"Loaded program '{self.program.name}' ({len(self.program.points)} points).")
            return self.program.to_dict()

    def get_programs_list(self) -> list[str]:
        now = time.perf_counter()
        if self._saved_programs_cache is None or (now - self._saved_programs_ts) > 2.0:
            self._saved_programs_cache = list_programs(self.programs_dir)
            self._saved_programs_ts = now
        return list(self._saved_programs_cache)

    def _build_state_locked(self, state: RobotState | None) -> dict[str, Any]:
        base: dict[str, Any] = {
            "connected": self.ctrl is not None,
            "connecting": self._connecting,
            "mode": self.mode,
            "port": self.port,
            "robot_id": self.robot_id,
            "teach_mode": self.teach_mode,
            "busy": self.busy,
            "active_task": "Connecting..." if self._connecting else self.active_task,
            "faulted": False,
            "faults": [],
            "joint_names": list(JOINT_NAMES),
            "joint_limits_deg": np.rad2deg(self.ctrl.joint_limits if self.ctrl is not None else JOINT_LIMITS).tolist(),
            "gripper_pct": _finite_float(self.gripper_pct, 1) or 0.0,
            "grip_strength_pct": _finite_float(self.grip_strength_pct, 1) or 60.0,
            "floor_z_m": _finite_float(self.program.floor_z_m, 4) or 0.0,
            "base_xyz_m": [float(v) for v in forward_kinematics(np.asarray(self.program.base_q_rad))[:3, 3]],
            "above_points": self._above_cache,
            "logs": list(self._logs)[-40:],
            "program": self.program.to_dict(),
            "saved_programs": self.get_programs_list(),
        }
        if self.ctrl is None or state is None:
            body_poses, ee_pose = self.visuals.compute_body_poses(START_Q, self.gripper_pct)
            base["body_poses"] = body_poses
            base["ee_pose"] = ee_pose
            return base
        q = state.q_measured if state.is_valid else state.q_estimated
        caps = build_link_capsules(q)
        if np.isfinite(state.gripper_measured):
            self.gripper_pct = round(float(state.gripper_measured) * 100.0, 1)
        body_poses, ee_pose = self.visuals.compute_body_poses(q, self.gripper_pct)
        base.update({
            "faulted": self.ctrl.safety.is_faulted,
            "faults": list(self.ctrl.safety.active_faults),
            "q_deg": _finite_list(np.rad2deg(q), 2),
            "ee_xyz_mm": _finite_list(state.ee_position_m * 1000.0, 2),
            "gripper_pct": _finite_float(self.gripper_pct, 1) or 0.0,
            "voltage_v": _finite_list(state.voltage_v, 2),
            "temp_c": _finite_list(state.temperature_c, 1),
            "current_ma": None if state.current_ma is None else _finite_list(state.current_ma, 1),
            "is_valid": bool(state.is_valid),
            "comm_latency_ms": _finite_float(state.comm_latency_ms, 2) or 0.0,
            "body_poses": body_poses,
            "ee_pose": ee_pose,
            "links": [
                {"name": c.name, "p1": c.p1.tolist(), "p2": c.p2.tolist(), "r": c.radius_m}
                for c in caps
            ],
        })
        return base

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            if self._connecting or self.ctrl is None:
                return self._build_state_locked(None)
            if self.busy:
                state = self.ctrl.estimator.last_state or self._last_valid_state
            else:
                now = time.perf_counter()
                if (
                    self.mode == "hardware"
                    and self._last_valid_state is not None
                    and (now - self._last_read_ts) < 0.04
                ):
                    state = self._last_valid_state
                else:
                    state = self.ctrl.read_state()
                    self._last_read_ts = now
            if state is not None and self.teach_mode and not self.busy and (
                not state.is_valid or any("abnormal_position_jump" in f for f in state.abnormal_flags)
            ):
                self.ctrl.estimator.reset()
                state = self.ctrl.read_state()
                self._last_read_ts = time.perf_counter()
            if state is not None and state.is_valid:
                self._last_valid_state = state
            elif state is None:
                state = self._last_valid_state
            return self._build_state_locked(state)
