"""Centralized, validated configuration dataclasses for the SO-101 control stack."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .so101_model import N_JOINTS

DEFAULT_SCENE_PATH = Path(__file__).resolve().parents[1] / "models" / "so101" / "scene.xml"


def _vec_tuple(vals: Any, n: int, name: str, *, non_neg: bool = False) -> tuple[float, ...]:
    arr = np.asarray(vals, dtype=float)
    if arr.shape != (n,) or not np.all(np.isfinite(arr)) or (non_neg and np.any(arr < 0.0)):
        qual = "finite non-negative" if non_neg else "finite"
        raise ValueError(f"{name} must have {n} {qual} values.")
    return tuple(float(x) for x in arr)


def _require_positive(name: str, val: float) -> None:
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")


@dataclass
class PayloadConfig:
    """Rigid payload attached at ``gripper_frame_link`` (origin between jaws, +z outward)."""

    mass_kg: float = 0.0
    com_local_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    inertia_diag_kg_m2: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if not np.isfinite(self.mass_kg) or self.mass_kg < 0.0:
            raise ValueError("Payload mass_kg must be finite and non-negative.")
        self.com_local_m = _vec_tuple(self.com_local_m, 3, "Payload com_local_m")  # type: ignore[assignment]
        self.inertia_diag_kg_m2 = _vec_tuple(self.inertia_diag_kg_m2, 3, "Payload inertia_diag_kg_m2", non_neg=True)  # type: ignore[assignment]


@dataclass
class FrictionConfig:
    """Joint friction parameters [N*m and N*m*s/rad] (uncalibrated MJCF defaults until identified)."""

    coulomb_nm: tuple[float, ...] = (0.052, 0.052, 0.052, 0.052, 0.052)
    viscous_nms_rad: tuple[float, ...] = (0.60, 0.60, 0.60, 0.60, 0.60)
    velocity_transition_rad_s: float = 0.02
    calibrated: bool = False

    def __post_init__(self) -> None:
        self.coulomb_nm = _vec_tuple(self.coulomb_nm, N_JOINTS, "coulomb_nm", non_neg=True)
        self.viscous_nms_rad = _vec_tuple(self.viscous_nms_rad, N_JOINTS, "viscous_nms_rad", non_neg=True)
        _require_positive("velocity_transition_rad_s", self.velocity_transition_rad_s)


@dataclass
class DynamicsConfig:
    """Configuration for rigid-body dynamics and torque feasibility checks."""

    scene_path: str = str(DEFAULT_SCENE_PATH)
    gravity_m_s2: tuple[float, float, float] = (0.0, 0.0, -9.81)
    motor_voltage_v: float = 7.4
    torque_safety_factor: float = 0.70
    payload: PayloadConfig = field(default_factory=PayloadConfig)
    friction: FrictionConfig = field(default_factory=FrictionConfig)

    def __post_init__(self) -> None:
        self.gravity_m_s2 = _vec_tuple(self.gravity_m_s2, 3, "gravity_m_s2")  # type: ignore[assignment]
        if not np.isfinite(self.motor_voltage_v) or not 6.0 <= self.motor_voltage_v <= 7.4:
            raise ValueError("motor_voltage_v must be within STS3215-C001 rated 6.0..7.4 V.")
        if not np.isfinite(self.torque_safety_factor) or not 0.0 < self.torque_safety_factor <= 1.0:
            raise ValueError("torque_safety_factor must be in (0, 1].")


@dataclass
class CollisionConfig:
    """Configuration for analytical capsule/obstacle collision detection."""

    safety_margin_m: float = 0.015
    table_z_m: float = 0.0
    edge_step_rad: float = 0.05
    gripper_tip_table_radius_m: float | None = None
    use_mujoco_crosscheck: bool = False
    scene_path: str = str(DEFAULT_SCENE_PATH)

    def __post_init__(self) -> None:
        if not np.isfinite(self.safety_margin_m) or self.safety_margin_m < 0.0:
            raise ValueError("safety_margin_m must be finite and non-negative.")
        if not np.isfinite(self.table_z_m):
            raise ValueError("table_z_m must be finite.")
        if self.gripper_tip_table_radius_m is not None and (
            not np.isfinite(self.gripper_tip_table_radius_m) or self.gripper_tip_table_radius_m < 0.0
        ):
            raise ValueError("gripper_tip_table_radius_m must be finite and non-negative.")
        _require_positive("edge_step_rad", self.edge_step_rad)


@dataclass
class CostWeights:
    """Weights for the multi-objective RRT* path cost."""

    distance: float = 1.0
    clearance: float = 0.35
    joint_limits: float = 0.20
    torque: float = 0.0
    singularity: float = 0.0
    soft_clearance_m: float = 0.05

    def __post_init__(self) -> None:
        vals = (self.distance, self.clearance, self.joint_limits, self.torque, self.singularity)
        if not all(np.isfinite(v) and v >= 0.0 for v in vals) or self.distance <= 0.0:
            raise ValueError("Cost weights must be finite and non-negative, with distance > 0.")
        _require_positive("soft_clearance_m", self.soft_clearance_m)


@dataclass
class RRTStarConfig:
    """Configuration for 5D joint-space RRT* motion planning."""

    max_iterations: int = 1200
    timeout_s: float = 5.0
    max_step_rad: float = 0.35
    search_radius_rad: float = 0.75
    goal_bias: float = 0.20
    goal_tolerance_rad: float = 0.05
    seed: int = 42
    smooth_iterations: int = 80
    early_stop_after_goal_iters: int | None = 50
    weights: CostWeights = field(default_factory=CostWeights)

    def __post_init__(self) -> None:
        if self.max_iterations < 1 or self.smooth_iterations < 0:
            raise ValueError("Require max_iterations >= 1 and smooth_iterations >= 0.")
        for k in ("timeout_s", "max_step_rad", "search_radius_rad", "goal_tolerance_rad"):
            _require_positive(k, getattr(self, k))
        if not 0.0 <= self.goal_bias <= 1.0:
            raise ValueError("goal_bias must be in [0, 1].")
        if self.early_stop_after_goal_iters is not None and self.early_stop_after_goal_iters < 0:
            raise ValueError("early_stop_after_goal_iters must be non-negative when set.")


@dataclass
class EstimatorConfig:
    """Configuration for the 6-servo alpha-beta-gamma state estimator."""

    alpha: float = 0.55
    beta: float = 0.18
    gamma: float = 0.015
    velocity_blend: float = 0.35
    stale_timeout_s: float = 0.25
    max_comm_failures: int = 5
    max_jump_rad: float = 0.50
    voltage_range_v: tuple[float, float] = (5.5, 8.5)
    max_temp_c: float = 65.0

    def __post_init__(self) -> None:
        if not (0.0 < self.alpha <= 1.0 and 0.0 <= self.beta <= 1.0 and 0.0 <= self.gamma <= 1.0):
            raise ValueError("Filter gains must satisfy alpha in (0,1], beta/gamma in [0,1].")
        if not 0.0 <= self.velocity_blend <= 1.0:
            raise ValueError("velocity_blend must be in [0, 1].")
        if self.stale_timeout_s <= 0.0 or self.max_comm_failures < 1 or self.max_jump_rad <= 0.0:
            raise ValueError("Invalid timeout, comm failure threshold, or jump threshold.")


@dataclass
class FeedbackConfig:
    """Configuration for outer-loop supervisory feedback control."""

    loop_hz: float = 50.0
    joint_error_warn_rad: float = float(np.deg2rad(5.0))
    joint_error_fault_rad: float = float(np.deg2rad(15.0))
    cartesian_error_warn_m: float = 0.015
    cartesian_error_fault_m: float = 0.040
    deadband_rad: float = 0.0035
    kp_outer: float = 0.15
    ki_outer: float = 1.20
    unwind_factor: float = 3.0
    max_trim_rate_rad_s: float = 0.35
    velocity_preview_s: float = 0.020
    max_correction_rad: float = float(np.deg2rad(6.0))
    disturbance_window_s: float = 0.40
    persistent_loss_s: float = 1.50
    unexpected_move_rad: float = float(np.deg2rad(3.0))
    saturation_load_ratio: float = 0.85

    def __post_init__(self) -> None:
        _require_positive("loop_hz", self.loop_hz)
        if not (0.0 < self.joint_error_warn_rad < self.joint_error_fault_rad):
            raise ValueError("Require 0 < joint_error_warn_rad < joint_error_fault_rad.")
        if not (0.0 < self.cartesian_error_warn_m < self.cartesian_error_fault_m):
            raise ValueError("Require 0 < cartesian_error_warn_m < cartesian_error_fault_m.")
        if self.kp_outer < 0.0 or self.ki_outer < 0.0 or self.max_correction_rad <= 0.0:
            raise ValueError("Outer loop gains must be non-negative and max_correction_rad > 0.")
        if not np.isfinite(self.velocity_preview_s) or not 0.0 <= self.velocity_preview_s <= 0.1:
            raise ValueError("velocity_preview_s must be in [0.0, 0.1] s.")


@dataclass
class TrajectoryConfig:
    """Configuration for time-optimal jerk/acceleration/torque-bounded trajectories."""

    dt: float = 0.02
    max_joint_vel_rad_s: float = 2.2
    max_joint_acc_rad_s2: float = 6.0
    max_joint_jerk_rad_s3: float = 35.0
    max_cartesian_vel_m_s: float = 0.25

    def __post_init__(self) -> None:
        for k in ("dt", "max_joint_vel_rad_s", "max_joint_acc_rad_s2", "max_joint_jerk_rad_s3", "max_cartesian_vel_m_s"):
            _require_positive(k, getattr(self, k))


@dataclass
class SafetyConfig:
    """Thresholds for the centralized SafetyManager."""

    joint_limit_margin_rad: float = 0.015
    max_joint_vel_rad_s: float = 3.5
    max_joint_acc_rad_s2: float = 14.0
    max_temp_c: float = 65.0
    max_current_ma: float = 1800.0
    min_voltage_v: float = 5.8
    max_voltage_v: float = 8.2
    min_clearance_m: float = 0.008
    workspace_z_min_m: float = 0.010
    workspace_radius_max_m: float = 0.55
    max_tracking_error_rad: float = float(np.deg2rad(18.0))
    max_cartesian_error_m: float = 0.050

    def __post_init__(self) -> None:
        if self.joint_limit_margin_rad < 0.0 or self.min_clearance_m < 0.0:
            raise ValueError("Margins and clearances must be non-negative.")
        if self.min_voltage_v >= self.max_voltage_v:
            raise ValueError("min_voltage_v must be less than max_voltage_v.")


@dataclass
class RobotSystemConfig:
    """Top-level bundle of all SO-101 subsystem configurations."""

    dynamics: DynamicsConfig = field(default_factory=DynamicsConfig)
    collision: CollisionConfig = field(default_factory=CollisionConfig)
    planner: RRTStarConfig = field(default_factory=RRTStarConfig)
    estimator: EstimatorConfig = field(default_factory=EstimatorConfig)
    feedback: FeedbackConfig = field(default_factory=FeedbackConfig)
    trajectory: TrajectoryConfig = field(default_factory=TrajectoryConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RobotSystemConfig":
        dyn_raw = dict(data.get("dynamics", {}))
        dyn = DynamicsConfig(
            payload=PayloadConfig(**dyn_raw.pop("payload", {})),
            friction=FrictionConfig(**dyn_raw.pop("friction", {})),
            **dyn_raw,
        )
        plan_raw = dict(data.get("planner", {}))
        planner = RRTStarConfig(weights=CostWeights(**plan_raw.pop("weights", {})), **plan_raw)
        return cls(
            dynamics=dyn,
            collision=CollisionConfig(**data.get("collision", {})),
            planner=planner,
            estimator=EstimatorConfig(**data.get("estimator", {})),
            feedback=FeedbackConfig(**data.get("feedback", {})),
            trajectory=TrajectoryConfig(**data.get("trajectory", {})),
            safety=SafetyConfig(**data.get("safety", {})),
        )

    @classmethod
    def load(cls, path: str | Path) -> "RobotSystemConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
