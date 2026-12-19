"""Telemetry and robot-state data types plus calibrated degree/radian conversions."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .so101_model import JOINT_NAMES, N_JOINTS

ALL_SERVO_NAMES = JOINT_NAMES + ("gripper",)
N_SERVOS = len(ALL_SERVO_NAMES)


@dataclass(frozen=True)
class RawServoTelemetry:
    """Synchronized raw telemetry packet across all 6 servos.

    ``load_ratio`` is signed PWM duty fraction in ``[-1, 1]`` from
    ``Present_Load``, NOT a direct torque or force measurement.
    """

    timestamp_s: float
    position_rad: np.ndarray
    velocity_rad_s: np.ndarray | None = None
    load_ratio: np.ndarray | None = None
    current_ma: np.ndarray | None = None
    voltage_v: np.ndarray | None = None
    temperature_c: np.ndarray | None = None
    comm_ok: bool = True
    comm_latency_ms: float = 0.0
    error_message: str = ""


@dataclass(frozen=True)
class RobotState:
    """Timestamped robot state explicitly separating measured vs estimated values."""

    timestamp_s: float
    q_measured: np.ndarray
    gripper_measured: float
    qd_measured: np.ndarray | None
    load_ratio: np.ndarray
    current_ma: np.ndarray | None
    voltage_v: np.ndarray
    temperature_c: np.ndarray
    q_estimated: np.ndarray
    qd_estimated: np.ndarray
    qdd_estimated: np.ndarray
    ee_position_m: np.ndarray
    ee_rotation: np.ndarray
    is_valid: bool
    is_stale: bool
    abnormal_flags: tuple[str, ...]
    consecutive_comm_failures: int
    total_comm_failures: int
    comm_latency_ms: float
    estimation_latency_ms: float


def degrees_to_model_radians(
    servo_deg: np.ndarray | dict[str, float],
    zero_deg: np.ndarray | None = None,
    sign: np.ndarray | None = None,
) -> np.ndarray:
    """Convert calibrated LeRobot servo degrees into SO-101 model radians."""
    deg_arr = (
        np.array([servo_deg[name] for name in JOINT_NAMES], dtype=float)
        if isinstance(servo_deg, dict)
        else np.asarray(servo_deg, dtype=float).reshape(-1)
    )
    if deg_arr.shape != (N_JOINTS,):
        raise ValueError(f"Expected {N_JOINTS} joint degree values.")
    z = np.zeros(N_JOINTS, dtype=float) if zero_deg is None else np.asarray(zero_deg, dtype=float)
    s = np.ones(N_JOINTS, dtype=float) if sign is None else np.asarray(sign, dtype=float)
    return np.deg2rad(s * (deg_arr - z))


def model_radians_to_degrees(
    q_rad: np.ndarray,
    zero_deg: np.ndarray | None = None,
    sign: np.ndarray | None = None,
) -> np.ndarray:
    """Convert SO-101 model radians into calibrated LeRobot servo degrees."""
    q_arr = np.asarray(q_rad, dtype=float).reshape(-1)
    if q_arr.shape != (N_JOINTS,):
        raise ValueError(f"Expected {N_JOINTS} joint radian values.")
    z = np.zeros(N_JOINTS, dtype=float) if zero_deg is None else np.asarray(zero_deg, dtype=float)
    s = np.ones(N_JOINTS, dtype=float) if sign is None else np.asarray(sign, dtype=float)
    return z + s * np.rad2deg(q_arr)
