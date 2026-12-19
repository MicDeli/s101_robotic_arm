"""Physics-stepping MuJoCo backend implementing ``src.controller.RobotBackend``."""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from src.so101_model import JOINT_NAMES, N_JOINTS
from src.state_estimator import N_SERVOS, RawServoTelemetry

ROOT = Path(__file__).resolve().parents[1]


class MujocoBackend:
    """Simulated 6-servo SO-101 backend supporting fault/disturbance injection."""

    def __init__(
        self,
        initial_q: np.ndarray,
        *,
        scene_path: Path | None = None,
        dt: float = 0.02,
    ) -> None:
        path = scene_path or (ROOT / "models" / "so101" / "scene.xml")
        self.model = mujoco.MjModel.from_xml_path(str(path))
        self.data = mujoco.MjData(self.model)
        self.qadr = np.array([self.model.joint(n).qposadr[0] for n in JOINT_NAMES], dtype=int)
        self.dadr = np.array([self.model.joint(n).dofadr[0] for n in JOINT_NAMES], dtype=int)
        self.act_ids = np.array([self.model.actuator(n).id for n in JOINT_NAMES], dtype=int)
        self.base_forcerange = self.model.actuator_forcerange[self.act_ids].copy()

        self.dt = dt
        self.substeps = max(1, int(round(dt / self.model.opt.timestep)))
        self.sim_time = 0.0
        self._last_read_ts = -1e-4
        self.torque_enabled = True
        self._disturbance: tuple[int, float, float, float] | None = None
        self._comm_drop: tuple[float, float] | None = None
        self._force_cap: float | None = None
        self.reset(initial_q)

    def reset(self, q: np.ndarray) -> None:
        self.data.qpos[:] = self.data.qvel[:] = self.data.qacc[:] = 0.0
        self.data.qpos[self.qadr] = q
        self.data.ctrl[self.act_ids] = q
        self.data.qfrc_applied[:] = 0.0
        self.model.actuator_forcerange[self.act_ids] = self.base_forcerange
        self._disturbance = self._comm_drop = self._force_cap = None
        self.torque_enabled = True
        self.sim_time = 0.0
        self._last_read_ts = -1e-4
        mujoco.mj_forward(self.model, self.data)

    def set_disturbance(self, joint_idx: int, torque_nm: float, t_start: float, t_end: float) -> None:
        self._disturbance = (joint_idx, torque_nm, t_start, t_end)

    def set_torque_cap(self, cap_nm: float | None) -> None:
        self._force_cap = cap_nm
        self.model.actuator_forcerange[self.act_ids] = (
            self.base_forcerange if cap_nm is None else np.array([[-cap_nm, cap_nm]] * N_JOINTS)
        )

    def set_comm_drop(self, t_start: float, t_end: float) -> None:
        self._comm_drop = (t_start, t_end)

    def read_telemetry(self) -> RawServoTelemetry:
        ts = max(self.sim_time, self._last_read_ts + 1e-4)
        self._last_read_ts = ts
        if self._comm_drop is not None and self._comm_drop[0] <= ts <= self._comm_drop[1]:
            return RawServoTelemetry(
                timestamp_s=ts,
                position_rad=np.zeros(N_SERVOS),
                comm_ok=False,
                comm_latency_ms=5.0,
                error_message="simulated_bus_timeout",
            )

        q = self.data.qpos[self.qadr].copy()
        qd = self.data.qvel[self.dadr].copy()
        forces = self.data.actuator_force[self.act_ids].copy()
        cap = self._force_cap if self._force_cap is not None else float(np.max(np.abs(self.base_forcerange)))
        load_arm = np.clip(forces / max(cap, 1e-6), -1.0, 1.0)
        return RawServoTelemetry(
            timestamp_s=ts,
            position_rad=np.append(q, 0.0),
            velocity_rad_s=np.append(qd, 0.0),
            load_ratio=np.append(load_arm, 0.0),
            current_ma=np.append(np.abs(load_arm) * 800.0, 50.0),
            voltage_v=np.full(N_SERVOS, 7.4),
            temperature_c=np.full(N_SERVOS, 34.0),
            comm_ok=True,
            comm_latency_ms=0.5,
        )

    def send_joint_command(self, q_rad: np.ndarray) -> None:
        if self.torque_enabled:
            self.data.ctrl[self.act_ids] = q_rad
        for _ in range(self.substeps):
            self.data.qfrc_applied[:] = 0.0
            if self._disturbance is not None:
                j_idx, tau_nm, t0, t1 = self._disturbance
                if t0 <= self.sim_time <= t1:
                    self.data.qfrc_applied[self.dadr[j_idx]] = tau_nm
            mujoco.mj_step(self.model, self.data)
            self.sim_time += self.model.opt.timestep

    def set_gripper(self, value: float) -> None:
        self.data.ctrl[self.model.actuator("gripper").id] = value

    def ensure_torque_enabled(self) -> None:
        self.torque_enabled = True

    def is_torque_enabled(self) -> bool:
        return self.torque_enabled

    def disable_torque(self) -> None:
        self.torque_enabled = False
        self.model.actuator_forcerange[self.act_ids] = 0.0

    def disconnect(self, disable_torque: bool = False) -> None:
        if disable_torque:
            self.disable_torque()
