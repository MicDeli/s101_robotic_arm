"""State estimation module for the 6-servo SO-101 arm using STS3215 telemetry.

Uses a low-latency alpha-beta-gamma tracking filter with optional complementary
fusion of measured servo velocity, while detecting abnormal readings, position
jumps, stale telemetry, and communication failures.
"""
from __future__ import annotations

import time

import numpy as np

from .config import EstimatorConfig
from .forward_kinematics import forward_kinematics_pose
from .robot_state import (
    ALL_SERVO_NAMES,
    N_SERVOS,
    RawServoTelemetry,
    RobotState,
    degrees_to_model_radians,
    model_radians_to_degrees,
)
from .so101_model import JOINT_LIMITS, N_JOINTS

__all__ = [
    "ALL_SERVO_NAMES",
    "N_SERVOS",
    "RawServoTelemetry",
    "RobotState",
    "StateEstimator",
    "degrees_to_model_radians",
    "model_radians_to_degrees",
]


def _extract_channel(
    raw: np.ndarray | None, default_val: float, flag_name: str, flags: list[str]
) -> tuple[np.ndarray, bool]:
    arr = np.full(N_SERVOS, default_val, dtype=float) if raw is None else np.asarray(raw, dtype=float).reshape(-1)
    if arr.shape != (N_SERVOS,) or not np.all(np.isfinite(arr)):
        flags.append(flag_name)
        return np.full(N_SERVOS, default_val, dtype=float), False
    return arr, True


class StateEstimator:
    """Low-latency alpha-beta-gamma + complementary state estimator for the SO-101."""

    def __init__(self, config: EstimatorConfig | None = None) -> None:
        self.config = config or EstimatorConfig()
        self.reset()

    def reset(self) -> None:
        self._initialized = False
        self._last_timestamp: float | None = None
        self._q_est = np.zeros(N_JOINTS, dtype=float)
        self._qd_est = np.zeros(N_JOINTS, dtype=float)
        self._qdd_est = np.zeros(N_JOINTS, dtype=float)
        self._last_state: RobotState | None = None
        self._consecutive_comm_failures = 0
        self._total_comm_failures = 0

    @property
    def last_state(self) -> RobotState | None:
        return self._last_state

    def check_staleness(self, now_s: float) -> bool:
        """Return True if no valid telemetry has arrived within ``stale_timeout_s``."""
        return self._last_timestamp is None or (now_s - self._last_timestamp) > self.config.stale_timeout_s

    def _handle_comm_failure(self, telemetry: RawServoTelemetry, now: float, t_start: float) -> RobotState:
        self._consecutive_comm_failures += 1
        self._total_comm_failures += 1
        flags = [f"comm_error:{telemetry.error_message or 'read_failed'}"]
        stale = self.check_staleness(now)
        if stale:
            flags.append("stale_telemetry")
        if self._last_state is not None:
            p_ee, r_ee = self._last_state.ee_position_m.copy(), self._last_state.ee_rotation.copy()
            q_m, grip_m = self._last_state.q_measured.copy(), self._last_state.gripper_measured
        else:
            p_ee, r_ee = forward_kinematics_pose(self._q_est)
            q_m, grip_m = self._q_est.copy(), 0.0
        state = RobotState(
            timestamp_s=telemetry.timestamp_s,
            q_measured=q_m,
            gripper_measured=grip_m,
            qd_measured=None,
            load_ratio=np.zeros(N_SERVOS, dtype=float),
            current_ma=None,
            voltage_v=np.full(N_SERVOS, np.nan, dtype=float),
            temperature_c=np.full(N_SERVOS, np.nan, dtype=float),
            q_estimated=self._q_est.copy(),
            qd_estimated=self._qd_est.copy(),
            qdd_estimated=np.zeros(N_JOINTS, dtype=float),
            ee_position_m=p_ee,
            ee_rotation=r_ee,
            is_valid=False,
            is_stale=stale,
            abnormal_flags=tuple(flags),
            consecutive_comm_failures=self._consecutive_comm_failures,
            total_comm_failures=self._total_comm_failures,
            comm_latency_ms=telemetry.comm_latency_ms,
            estimation_latency_ms=(time.perf_counter() - t_start) * 1e3,
        )
        self._last_state = state
        return state

    def _update_filter(self, q_meas: np.ndarray, qd_meas: np.ndarray | None, ts: float) -> None:
        if not self._initialized or self._last_timestamp is None:
            self._q_est = q_meas.copy()
            self._qd_est = qd_meas.copy() if qd_meas is not None else np.zeros(N_JOINTS, dtype=float)
            self._qdd_est = np.zeros(N_JOINTS, dtype=float)
            self._initialized = True
        else:
            dt = ts - self._last_timestamp
            if dt > self.config.stale_timeout_s:
                # Re-seed after pauses (e.g. RRT* planning) rather than extrapolating qdd*dt^2.
                self._q_est = q_meas.copy()
                self._qd_est = qd_meas.copy() if qd_meas is not None else np.zeros(N_JOINTS, dtype=float)
                self._qdd_est = np.zeros(N_JOINTS, dtype=float)
            elif dt < 0.004:
                self._q_est = self._q_est + self.config.alpha * (q_meas - self._q_est)
            else:
                q_pred = self._q_est + self._qd_est * dt + 0.5 * self._qdd_est * (dt**2)
                qd_pred = self._qd_est + self._qdd_est * dt
                res = q_meas - q_pred
                self._q_est = np.clip(
                    q_pred + self.config.alpha * res, JOINT_LIMITS[:, 0] - 0.5, JOINT_LIMITS[:, 1] + 0.5
                )
                self._qd_est = qd_pred + (self.config.beta / dt) * res
                if qd_meas is not None and self.config.velocity_blend > 0.0:
                    w = self.config.velocity_blend
                    self._qd_est = (1.0 - w) * self._qd_est + w * qd_meas
                self._qdd_est = self._qdd_est + (2.0 * self.config.gamma / (dt**2)) * res
        self._last_timestamp = ts

    def update(self, telemetry: RawServoTelemetry, *, now_s: float | None = None) -> RobotState:
        """Ingest one 6-servo telemetry packet and return updated ``RobotState``."""
        t_start = time.perf_counter()
        now = telemetry.timestamp_s if now_s is None else now_s
        if not telemetry.comm_ok:
            return self._handle_comm_failure(telemetry, now, t_start)

        flags: list[str] = []
        pos = np.asarray(telemetry.position_rad, dtype=float).reshape(-1)
        pos_valid = pos.shape == (N_SERVOS,) and bool(np.all(np.isfinite(pos)))
        if not pos_valid:
            flags.append("invalid_position_reading")
        q_meas = pos[:N_JOINTS] if pos_valid else self._q_est.copy()
        grip_meas = float(pos[N_JOINTS]) if pos_valid else 0.0

        qd_meas: np.ndarray | None = None
        if telemetry.velocity_rad_s is not None:
            vel = np.asarray(telemetry.velocity_rad_s, dtype=float).reshape(-1)
            if vel.shape == (N_SERVOS,) and np.all(np.isfinite(vel)):
                qd_meas = vel[:N_JOINTS].copy()
            else:
                flags.append("invalid_velocity_reading")

        load, _ = _extract_channel(telemetry.load_ratio, 0.0, "invalid_load_reading", flags)
        voltage, v_ok = _extract_channel(telemetry.voltage_v, 7.4, "invalid_voltage_reading", flags)
        if v_ok:
            v_lo, v_hi = self.config.voltage_range_v
            if np.any(voltage < v_lo) or np.any(voltage > v_hi):
                flags.append("voltage_out_of_range")

        temp, t_ok = _extract_channel(telemetry.temperature_c, 30.0, "invalid_temperature_reading", flags)
        if t_ok and np.any(temp >= self.config.max_temp_c):
            flags.append("high_temperature")

        current: np.ndarray | None = None
        if telemetry.current_ma is not None:
            cur = np.asarray(telemetry.current_ma, dtype=float).reshape(-1)
            if cur.shape == (N_SERVOS,) and np.all(np.isfinite(cur)):
                current = cur.copy()
            else:
                flags.append("invalid_current_reading")

        stale = (now - telemetry.timestamp_s) > self.config.stale_timeout_s
        if stale:
            flags.append("stale_telemetry")

        if pos_valid and self._initialized and self._last_timestamp is not None:
            dt = telemetry.timestamp_s - self._last_timestamp
            if dt <= 0.0:
                flags.append("non_monotonic_timestamp")
                pos_valid = False
            elif dt <= self.config.stale_timeout_s:
                jump = float(np.max(np.abs(q_meas - self._q_est)))
                if jump > self.config.max_jump_rad:
                    flags.append(f"abnormal_position_jump:{jump:.3f}rad")
                    pos_valid = False

        if pos_valid and np.any(np.abs(q_meas) > 2.0 * np.pi):
            flags.append("position_out_of_physical_range")
            pos_valid = False

        if pos_valid:
            self._consecutive_comm_failures = 0
            self._update_filter(q_meas, qd_meas, telemetry.timestamp_s)
        else:
            self._consecutive_comm_failures += 1
            self._total_comm_failures += 1

        p_ee, r_ee = forward_kinematics_pose(self._q_est)
        state = RobotState(
            timestamp_s=telemetry.timestamp_s,
            q_measured=q_meas.copy(),
            gripper_measured=grip_meas,
            qd_measured=qd_meas,
            load_ratio=load.copy(),
            current_ma=current,
            voltage_v=voltage.copy(),
            temperature_c=temp.copy(),
            q_estimated=self._q_est.copy(),
            qd_estimated=self._qd_est.copy(),
            qdd_estimated=self._qdd_est.copy(),
            ee_position_m=p_ee,
            ee_rotation=r_ee,
            is_valid=pos_valid and not stale and ("non_monotonic_timestamp" not in flags),
            is_stale=stale,
            abnormal_flags=tuple(flags),
            consecutive_comm_failures=self._consecutive_comm_failures,
            total_comm_failures=self._total_comm_failures,
            comm_latency_ms=telemetry.comm_latency_ms,
            estimation_latency_ms=(time.perf_counter() - t_start) * 1e3,
        )
        self._last_state = state
        return state
