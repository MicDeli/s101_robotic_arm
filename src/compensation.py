"""Bounded gravity and friction feedforward for position-controlled STS3215 servos.

IMPORTANT:
- The STS3215 operates in internal Position Control mode (``Operating_Mode = 0``).
- This module NEVER sends raw torque commands to motors. Instead, it maps
  model-estimated gravity/friction torques into strictly bounded joint
  ``Goal_Position`` offsets (``rad``) using empirically identified compliance
  and friction parameters.
- Offset feedforward defaults to disabled unless a hardware-bound
  ``CompensationProfile`` is explicitly loaded and verified.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .dynamics import SO101Dynamics
from .so101_model import JOINT_NAMES, N_JOINTS


@dataclass
class CompensationProfile:
    """Empirically fitted servo compliance and friction feedforward profile."""

    compliance_rad_Nm: np.ndarray
    coulomb_rad: np.ndarray
    viscous_s: np.ndarray
    velocity_transition: float = 0.003
    max_offset_rad: float = float(np.deg2rad(2.0))
    binding: dict[str, Any] = field(default_factory=dict)
    evidence: dict[str, Any] = field(default_factory=dict)
    shoulder_offset_rad: float | None = None

    def __post_init__(self) -> None:
        for name, upper in (
            ("compliance_rad_Nm", 0.2),
            ("coulomb_rad", float(np.deg2rad(2.0))),
            ("viscous_s", 0.5),
        ):
            arr = np.asarray(getattr(self, name), dtype=float)
            if arr.shape != (N_JOINTS,) or not np.all(np.isfinite(arr)) or np.any((arr < 0.0) | (arr > upper)):
                raise ValueError(f"Invalid compensation parameter: {name}")
            setattr(self, name, arr)

        if (
            not np.isfinite([self.velocity_transition, self.max_offset_rad]).all()
            or not 0.001 <= self.velocity_transition <= 0.05
            or not 0.0 < self.max_offset_rad <= np.deg2rad(2.0)
        ):
            raise ValueError("Invalid compensation smoothing or max_offset_rad bound.")

        if self.shoulder_offset_rad is not None and not 0.0 < self.shoulder_offset_rad <= np.deg2rad(4.5):
            raise ValueError("Invalid shoulder_offset_rad bound.")

        self.offset_limits = np.full(N_JOINTS, self.max_offset_rad, dtype=float)
        if self.shoulder_offset_rad is not None:
            self.offset_limits[JOINT_NAMES.index("shoulder_lift")] = self.shoulder_offset_rad

    @classmethod
    def load(cls, path: str | Path) -> "CompensationProfile":
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if data.pop("version", None) != 1 or data.pop("joint_names", None) != list(JOINT_NAMES):
            raise ValueError("Unsupported compensation profile version or joint order.")
        return cls(**data)

    def position_offset(
        self, gravity_torque_nm: np.ndarray, velocity_rad_s: np.ndarray
    ) -> np.ndarray:
        """Compute bounded position offset [rad] compensating gravity deflection & friction."""
        g = np.asarray(gravity_torque_nm, dtype=float)
        qd = np.asarray(velocity_rad_s, dtype=float)
        raw = (
            self.compliance_rad_Nm * g
            + self.coulomb_rad * np.tanh(qd / self.velocity_transition)
            + self.viscous_s * qd
        )
        return np.clip(raw, -self.offset_limits, self.offset_limits)

    def verify_binding_dict(
        self,
        *,
        robot_id: str,
        zero_deg: np.ndarray,
        sign: np.ndarray,
        servo_registers: dict[str, dict[str, int]] | None = None,
    ) -> None:
        """Validate that the robot ID, axis mapping, and servo gains match this profile."""
        bound_zero = np.asarray(self.binding.get("zero_deg", []), dtype=float)
        bound_sign = np.asarray(self.binding.get("sign", []), dtype=float)
        if (
            self.binding.get("robot_id") != robot_id
            or bound_zero.shape != (N_JOINTS,)
            or bound_sign.shape != (N_JOINTS,)
            or not np.allclose(bound_zero, zero_deg, atol=1e-4)
            or not np.array_equal(bound_sign, sign)
        ):
            raise ValueError("Compensation profile does not match robot_id or axis mapping.")
        if servo_registers is not None:
            expected = self.binding.get("servo_settings", {})
            required = {
                "P_Coefficient",
                "I_Coefficient",
                "D_Coefficient",
                "CW_Dead_Zone",
                "CCW_Dead_Zone",
            }
            if not required <= expected.keys():
                raise ValueError("Compensation profile lacks servo gain/dead-zone binding.")
            for reg in sorted(required):
                if servo_registers.get(reg) != expected[reg]:
                    raise ValueError(f"Servo {reg} differs from calibrated compensation binding.")


class GravityCompensationFeedforward:
    """Computes bounded Goal_Position gravity/friction feedforward offsets from SO101Dynamics."""

    def __init__(
        self,
        dynamics: SO101Dynamics,
        profile: CompensationProfile | None = None,
        *,
        enabled: bool = True,
    ) -> None:
        self.dynamics = dynamics
        self.profile = profile
        self.enabled = enabled and (profile is not None)

    def compute_offset(
        self,
        q_rad: np.ndarray,
        qd_rad_s: np.ndarray | None = None,
        qdd_rad_s2: np.ndarray | None = None,
        *,
        precomputed_torque_nm: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (feedforward_torque_nm, bounded_position_offset_rad)."""
        qd = (
            np.zeros(N_JOINTS, dtype=float)
            if qd_rad_s is None
            else np.asarray(qd_rad_s, dtype=float)
        )
        if precomputed_torque_nm is not None:
            tau_ff = np.asarray(precomputed_torque_nm, dtype=float)
        elif qd_rad_s is None and qdd_rad_s2 is None:
            tau_ff = self.dynamics.gravity_torque(q_rad)
        else:
            tau_ff = self.dynamics.total_torque(
                q_rad, qd, qdd_rad_s2, include_friction=False
            )
        if not self.enabled or self.profile is None:
            return tau_ff, np.zeros(N_JOINTS, dtype=float)
        return tau_ff, self.profile.position_offset(tau_ff, qd)
