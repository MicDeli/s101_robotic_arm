"""Feetech STS3215 hardware bus backend for the SO-101 control architecture.

Implements ``src.controller.RobotBackend`` via LeRobot's ``SO101Follower`` SDK
while keeping all serial/bus I/O strictly outside ``src/``.
"""
from __future__ import annotations

import time

import numpy as np

from hardware.bulk_read import BulkTelemetryReader
from src.so101_model import JOINT_NAMES, N_JOINTS
from src.state_estimator import (
    ALL_SERVO_NAMES,
    N_SERVOS,
    RawServoTelemetry,
    degrees_to_model_radians,
    model_radians_to_degrees,
)

ARM_LIST = list(JOINT_NAMES)
ALL_LIST = list(ALL_SERVO_NAMES)


class FeetechBusBackend:
    """Six-servo LeRobot STS3215 backend implementing ``RobotBackend``."""

    def __init__(
        self,
        port: str,
        robot_id: str,
        *,
        p_gain: int = 32,
        i_gain: int = 0,
        d_gain: int = 32,
        servo_acceleration: int = 0,
        max_servo_speed_deg_s: float = 0.0,
        zero_deg: np.ndarray | None = None,
        sign: np.ndarray | None = None,
        safety_margin_deg: float = 2.0,
    ) -> None:
        try:
            from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        except ImportError as exc:
            raise RuntimeError(f"Could not import LeRobot SO-101 SDK: {exc}") from exc

        self.port = port
        self.robot_id = robot_id
        self.robot = SO101Follower(
            SO101FollowerConfig(
                port=port,
                id=robot_id,
                use_degrees=True,
                position_p_coefficient=p_gain,
                position_i_coefficient=i_gain,
                position_d_coefficient=d_gain,
            )
        )
        self.bus = self.robot.bus
        self.zero_deg = np.zeros(N_JOINTS, dtype=float) if zero_deg is None else np.asarray(zero_deg, dtype=float)
        self.sign = np.ones(N_JOINTS, dtype=float) if sign is None else np.asarray(sign, dtype=float)
        self.safety_margin_deg = float(safety_margin_deg)
        self.servo_acceleration = int(np.clip(servo_acceleration, 0, 254))
        self.max_servo_speed_deg_s = float(max(0.0, max_servo_speed_deg_s))

        for name in ALL_LIST:
            cal, motor = self.robot.calibration.get(name), self.bus.motors.get(name)
            if cal is None or motor is None or cal.id != motor.id:
                raise RuntimeError(f"Calibration for '{robot_id}' missing or mismatched for '{name}'.")

        self._current_supported = True
        self._velocity_supported = True
        self._bulk = BulkTelemetryReader(self.bus, ALL_LIST)
        self._torque_enabled_cache = False
        self._configured = False
        self._read_count = 0
        self._cached_load = np.zeros(N_SERVOS, dtype=float)
        self._cached_cur: np.ndarray | None = None
        self._cached_volt = np.full(N_SERVOS, 7.4, dtype=float)
        self._cached_temp = np.full(N_SERVOS, 30.0, dtype=float)
        self._temp_buf = np.full((3, N_SERVOS), 30.0, dtype=float)
        self._limits_deg = self._compute_calibrated_limits_deg()
        self._last_gripper_cmd: float | None = None

    def connect(self) -> None:
        """Open serial bus and verify motor calibration without moving or changing torque."""
        if not self.bus.is_connected:
            self.bus.connect()
        if not self.robot.is_calibrated:
            self.bus.disconnect(disable_torque=False)
            raise RuntimeError(f"Motor calibration on '{self.port}' differs from saved '{self.robot_id}' file.")
        torque = self.bus.sync_read("Torque_Enable", ARM_LIST, normalize=False, num_retry=2)
        self._torque_enabled_cache = all(int(torque[n]) == 1 for n in ARM_LIST)
        init = self._bulk.initialize()
        if init is not None:
            load, volt, temp = init
            self._cached_load = np.array([load[n] for n in ALL_LIST], dtype=float) / 1000.0
            self._cached_volt = np.array([volt[n] for n in ALL_LIST], dtype=float) / 10.0
            t_init = np.array([temp[n] for n in ALL_LIST], dtype=float)
            self._cached_temp = t_init
            self._temp_buf[:] = t_init

    def _filter_temp(self, raw_temp: np.ndarray) -> np.ndarray:
        """3-sample rolling median rejects single-tick STS3215 thermistor/UART spikes."""
        self._temp_buf[0] = self._temp_buf[1]
        self._temp_buf[1] = self._temp_buf[2]
        self._temp_buf[2] = raw_temp
        return np.median(self._temp_buf, axis=0)

    def _compute_calibrated_limits_deg(self) -> np.ndarray:
        bounds = []
        for name in ARM_LIST:
            cal = self.robot.calibration[name]
            mid = 0.5 * (cal.range_min + cal.range_max)
            half = 0.5 * (cal.range_max - cal.range_min) * 360.0 / 4095.0
            lo, hi = -half, half
            if cal.range_min > mid:
                lo, hi = hi, lo
            bounds.append((lo, hi))
        return np.asarray(bounds, dtype=float)

    def calibrated_limits_deg(self) -> np.ndarray:
        """Return (5, 2) calibrated servo range in LeRobot degrees."""
        return self._limits_deg.copy()

    def calibrated_limits_rad(self) -> np.ndarray:
        """Return (5, 2) calibrated servo limits converted into model radians."""
        deg = self.calibrated_limits_deg()
        lo = degrees_to_model_radians(deg[:, 0] + self.safety_margin_deg, self.zero_deg, self.sign)
        hi = degrees_to_model_radians(deg[:, 1] - self.safety_margin_deg, self.zero_deg, self.sign)
        return np.column_stack([np.minimum(lo, hi), np.maximum(lo, hi)])

    def read_servo_snapshot(self) -> dict[str, dict[str, float | int | None]]:
        """Read stationary diagnostic registers across all 6 servos without changing torque."""
        pos = self.bus.sync_read("Present_Position", ALL_LIST, normalize=True, num_retry=2)
        goal = self.bus.sync_read("Goal_Position", ALL_LIST, normalize=True, num_retry=2)
        torque = self.bus.sync_read("Torque_Enable", ALL_LIST, normalize=False, num_retry=2)
        volt = self.bus.sync_read("Present_Voltage", ALL_LIST, normalize=False, num_retry=2)
        temp = self.bus.sync_read("Present_Temperature", ALL_LIST, normalize=False, num_retry=2)
        load = self.bus.sync_read("Present_Load", ALL_LIST, normalize=False, num_retry=2)
        p_gain = self.bus.sync_read("P_Coefficient", ALL_LIST, normalize=False, num_retry=2)
        d_gain = self.bus.sync_read("D_Coefficient", ALL_LIST, normalize=False, num_retry=2)
        try:
            cur = self.bus.sync_read("Present_Current", ALL_LIST, normalize=False, num_retry=1)
        except Exception:  # noqa: BLE001
            cur = None
            self._current_supported = False

        return {
            name: {
                "motor_id": self.bus.motors[name].id,
                "present_pos": float(pos[name]),
                "goal_pos": float(goal[name]),
                "torque_enable": int(torque[name]),
                "voltage_v": float(volt[name]) / 10.0,
                "temp_c": float(temp[name]),
                "load_ratio": float(load[name]) / 1000.0,
                "current_ma": None if cur is None else float(cur[name]) * 6.5,
                "p_gain": int(p_gain[name]),
                "d_gain": int(d_gain[name]),
            }
            for name in ALL_LIST
        }

    def read_telemetry(self) -> RawServoTelemetry:
        """Read synchronized 6-servo telemetry packet (single-packet GroupSyncRead when supported)."""
        t0 = time.perf_counter()
        try:
            idx = self._read_count
            self._read_count += 1
            vel_arr: np.ndarray | None = None
            if self._bulk.active:
                pos_raw, vel_raw, load_raw, volt_raw, temp_raw = self._bulk.read()
                arm_vel = np.array([vel_raw[n] for n in ARM_LIST], dtype=float) * (2.0 * np.pi / 4096.0) * self.sign
                vel_arr = np.append(arm_vel, float(vel_raw["gripper"]) * (2.0 * np.pi / 4096.0))
                self._cached_load = np.array([load_raw[n] for n in ALL_LIST], dtype=float) / 1000.0
                self._cached_volt = np.array([volt_raw[n] for n in ALL_LIST], dtype=float) / 10.0
                self._cached_temp = self._filter_temp(np.array([temp_raw[n] for n in ALL_LIST], dtype=float))
            else:
                pos_raw = self.bus.sync_read("Present_Position", ALL_LIST, normalize=True, num_retry=2)
                if self._velocity_supported:
                    try:
                        vel_raw = self.bus.sync_read("Present_Velocity", ALL_LIST, normalize=False, num_retry=1)
                        arm_vel = np.array([vel_raw[n] for n in ARM_LIST], dtype=float) * (2.0 * np.pi / 4096.0) * self.sign
                        vel_arr = np.append(arm_vel, float(vel_raw["gripper"]) * (2.0 * np.pi / 4096.0))
                    except Exception:  # noqa: BLE001
                        self._velocity_supported = False
                if idx == 0 or idx % 5 == 0:
                    load_raw = self.bus.sync_read("Present_Load", ALL_LIST, normalize=False, num_retry=1)
                    self._cached_load = np.array([load_raw[n] for n in ALL_LIST], dtype=float) / 1000.0
                if idx == 0 or idx % 25 == 0:
                    volt_raw = self.bus.sync_read("Present_Voltage", ALL_LIST, normalize=False, num_retry=1)
                    temp_raw = self.bus.sync_read("Present_Temperature", ALL_LIST, normalize=False, num_retry=1)
                    self._cached_volt = np.array([volt_raw[n] for n in ALL_LIST], dtype=float) / 10.0
                    self._cached_temp = self._filter_temp(np.array([temp_raw[n] for n in ALL_LIST], dtype=float))

            if (idx == 0 or idx % 10 == 0) and self._current_supported:
                try:
                    cur_raw = self.bus.sync_read("Present_Current", ALL_LIST, normalize=False, num_retry=1)
                    self._cached_cur = np.array([cur_raw[n] for n in ALL_LIST], dtype=float) * 6.5
                except Exception:  # noqa: BLE001
                    self._current_supported = False
                    self._cached_cur = None

            arm_q = degrees_to_model_radians({n: pos_raw[n] for n in ARM_LIST}, self.zero_deg, self.sign)
            t1 = time.perf_counter()
            return RawServoTelemetry(
                timestamp_s=t1,
                position_rad=np.append(arm_q, float(pos_raw["gripper"]) / 100.0),
                velocity_rad_s=vel_arr,
                load_ratio=self._cached_load.copy(),
                current_ma=None if self._cached_cur is None else self._cached_cur.copy(),
                voltage_v=self._cached_volt.copy(),
                temperature_c=self._cached_temp.copy(),
                comm_ok=True,
                comm_latency_ms=(t1 - t0) * 1000.0,
            )
        except Exception as exc:  # noqa: BLE001
            t1 = time.perf_counter()
            return RawServoTelemetry(
                timestamp_s=t1,
                position_rad=np.zeros(N_SERVOS, dtype=float),
                comm_ok=False,
                comm_latency_ms=(t1 - t0) * 1000.0,
                error_message=str(exc),
            )

    def send_joint_command(self, q_rad: np.ndarray) -> None:
        """Convert model radians to calibrated LeRobot degrees, clamp, and write Goal_Position."""
        deg = np.clip(model_radians_to_degrees(q_rad, self.zero_deg, self.sign), self._limits_deg[:, 0], self._limits_deg[:, 1])
        self.bus.sync_write("Goal_Position", {n: float(v) for n, v in zip(JOINT_NAMES, deg)}, num_retry=2)

    def set_gripper(self, value: float, *, strength_pct: float | None = None) -> None:
        """Command gripper percentage in [0, 100] with optional torque limit [10, 100]%."""
        target = float(np.clip(value, 0.0, 100.0))
        if self._last_gripper_cmd is None or target > self._last_gripper_cmd + 1.0:
            # Broadcast Torque_Enable=0 on servo 6 alone to clear any latched STS3215 Overload bit.
            self.bus.sync_write("Torque_Enable", {"gripper": 0}, normalize=False, num_retry=2)
            time.sleep(0.015)
        if strength_pct is not None:
            clamped = float(np.clip(strength_pct, 10.0, 100.0))
            raw_limit = int(round(500.0 * clamped / 100.0))
            self.bus.sync_write("Torque_Limit", {"gripper": raw_limit}, normalize=False, num_retry=2)
        self.bus.sync_write("Goal_Position", {"gripper": target}, num_retry=2)
        self.bus.sync_write("Torque_Enable", {"gripper": 1}, normalize=False, num_retry=2)
        self._last_gripper_cmd = target

    def set_teach_mode(self, enabled: bool) -> None:
        """Toggle 6-servo free-drive teach mode (safely primes Goal_Position on re-engage)."""
        if enabled:
            if self.bus.is_connected:
                self.bus.sync_write("Torque_Enable", dict.fromkeys(ALL_LIST, 0), normalize=False, num_retry=2)
                self._torque_enabled_cache = False
        else:
            self.ensure_torque_enabled()

    def set_motion_profile(
        self, acceleration: int | None = None, max_speed_deg_s: float | None = None
    ) -> None:
        """Configure volatile SRAM Acceleration and Goal_Velocity (default 0 for unthrottled streaming)."""
        acc = self.servo_acceleration if acceleration is None else int(np.clip(acceleration, 0, 254))
        spd_deg = self.max_servo_speed_deg_s if max_speed_deg_s is None else float(max(0.0, max_speed_deg_s))
        if spd_deg <= 0.0:
            raw_vel = dict.fromkeys(ARM_LIST, 0)
        else:
            phase = self.bus.sync_read("Phase", ARM_LIST, normalize=False, num_retry=2)
            steps_per_s = max(50, int(round(spd_deg * 4096.0 / 360.0)))
            raw_vel = {n: (steps_per_s if (int(phase[n]) & 4) else max(1, steps_per_s // 50)) for n in ARM_LIST}
        self.bus.sync_write("Acceleration", dict.fromkeys(ARM_LIST, acc), normalize=False, num_retry=2)
        self.bus.sync_write("Goal_Time", dict.fromkeys(ARM_LIST, 0), normalize=False, num_retry=2)
        self.bus.sync_write("Goal_Velocity", raw_vel, normalize=False, num_retry=2)

    def ensure_torque_enabled(self) -> None:
        """Prime Goal_Position = Present_Position, configure position mode, and enable torque."""
        if self._configured and self._torque_enabled_cache:
            return
        torque = self.bus.sync_read("Torque_Enable", ARM_LIST, normalize=False, num_retry=2)
        if not self._configured or any(int(torque[n]) != 1 for n in ARM_LIST):
            present = self.bus.sync_read("Present_Position", ALL_LIST, normalize=True, num_retry=2)
            self.bus.sync_write("Goal_Position", present, num_retry=2)
            if not self._configured:
                self.robot.configure()
                self.set_motion_profile()
                self._configured = True
            else:
                self.set_motion_profile()
                self.bus.sync_write("Torque_Enable", dict.fromkeys(ALL_LIST, 1), normalize=False, num_retry=2)
        self._torque_enabled_cache = True

    def is_torque_enabled(self) -> bool:
        if self._configured and self._torque_enabled_cache:
            return True
        try:
            torque = self.bus.sync_read("Torque_Enable", ARM_LIST, normalize=False, num_retry=1)
            self._torque_enabled_cache = all(int(torque[n]) == 1 for n in ARM_LIST)
        except Exception:  # noqa: BLE001
            pass
        return self._torque_enabled_cache

    def disable_torque(self) -> None:
        """Explicitly disable torque on arm joints (emergency or parked at rest)."""
        if self.bus.is_connected:
            self.bus.disable_torque(ARM_LIST, num_retry=2)
            self._torque_enabled_cache = False

    def disconnect(self, disable_torque: bool = False) -> None:
        if self.bus.is_connected:
            self.bus.disconnect(disable_torque=disable_torque)
            if disable_torque:
                self._torque_enabled_cache = False
