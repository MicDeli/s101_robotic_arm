"""Feetech STS3215-C001 actuator specifications and speed-torque envelope.

NOTE ON UNCALIBRATED PARAMETERS:
- Datasheet voltage-interpolated stall torque, rated torque, and no-load speed
  are provided for 6.0 V .. 7.4 V operation.
- Individual motor torque constants (Kt), gear train efficiencies, and
  winding resistance are NOT calibrated per-unit; therefore the ``Present_Load``
  (PWM duty proxy) and ``Present_Current`` registers MUST NOT be treated as
  calibrated shaft torque measurements.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class STS3215Spec:
    """Voltage-interpolated STS3215-C001 output-shaft ratings."""

    voltage_v: float = 7.4

    # Datasheet limits: 6.0 V and 7.4 V endpoints (kg*cm -> N*m via 0.0980665).
    KG_CM_TO_NM: float = 0.0980665
    UNCALIBRATED_KT_NOTE: str = (
        "Motor torque constant Kt and gear efficiency are uncalibrated; "
        "datasheet speed-torque envelope is used only for planning/supervisory bounds."
    )

    def __post_init__(self) -> None:
        if not np.isfinite(self.voltage_v) or not 6.0 <= self.voltage_v <= 7.4:
            raise ValueError("STS3215-C001 datasheet ratings are defined for 6.0 to 7.4 V.")

    def _interp(self, at_6v: float, at_74v: float) -> float:
        return float(np.interp(self.voltage_v, [6.0, 7.4], [at_6v, at_74v]))

    @property
    def no_load_speed_rad_s(self) -> float:
        """No-load output shaft speed [rad/s] (60 deg / 0.238 s .. 60 deg / 0.192 s)."""
        return self._interp(np.deg2rad(60.0) / 0.238, np.deg2rad(60.0) / 0.192)

    @property
    def stall_torque_nm(self) -> float:
        """Peak stall torque [N*m] (16.5 .. 19.5 kg*cm)."""
        return self.KG_CM_TO_NM * self._interp(16.5, 19.5)

    @property
    def rated_torque_nm(self) -> float:
        """Continuous rated torque [N*m] (4.0 .. 5.0 kg*cm)."""
        return self.KG_CM_TO_NM * self._interp(4.0, 5.0)

    def available_torque(self, velocity_rad_s: float | np.ndarray) -> np.ndarray:
        """Conservative linear DC speed-torque envelope [N*m] at ``velocity_rad_s``."""
        vel = np.abs(np.asarray(velocity_rad_s, dtype=float))
        fraction = np.clip(1.0 - vel / self.no_load_speed_rad_s, 0.0, 1.0)
        return self.stall_torque_nm * fraction
