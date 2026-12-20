"""Data models, JSON persistence, and floor-only config for Teach & Follow programs."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    CollisionConfig,
    FeedbackConfig,
    RobotSystemConfig,
    SafetyConfig,
    TrajectoryConfig,
)
from .so101_model import N_JOINTS, START_Q

VALID_POINT_KINDS = ("pick", "drop", "waypoint", "base")
DEFAULT_PROGRAMS_DIR = Path(__file__).resolve().parents[1] / "config" / "programs"


def safe_program_stem(name: str) -> str:
    """Sanitize a program name into a safe filename stem."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_")
    return cleaned or "untitled"


def make_floor_only_config(floor_z_m: float = 0.0, loop_hz: float = 100.0) -> RobotSystemConfig:
    """Build a RobotSystemConfig where the floor plane is the sole collision obstacle."""
    return RobotSystemConfig(
        collision=CollisionConfig(
            safety_margin_m=0.004,
            table_z_m=float(floor_z_m),
            edge_step_rad=0.05,
            gripper_tip_table_radius_m=0.002,
        ),
        feedback=FeedbackConfig(
            loop_hz=float(loop_hz),
            joint_error_warn_rad=float(np.deg2rad(6.0)),
            joint_error_fault_rad=float(np.deg2rad(18.0)),
            cartesian_error_warn_m=0.020,
            cartesian_error_fault_m=0.055,
        ),
        trajectory=TrajectoryConfig(
            dt=1.0 / float(loop_hz),
            max_joint_vel_rad_s=2.2,
            max_joint_acc_rad_s2=8.0,
            max_joint_jerk_rad_s3=80.0,
            max_cartesian_vel_m_s=0.30,
        ),
        safety=SafetyConfig(
            min_clearance_m=0.002,
            workspace_z_min_m=float(floor_z_m) + 0.002,
            workspace_radius_max_m=0.55,
            max_tracking_error_rad=float(np.deg2rad(20.0)),
            max_cartesian_error_m=0.065,
        ),
    )


@dataclass
class TaughtPoint:
    """Single recorded joint-space target with pick/drop gripper parameters."""

    id: str
    name: str
    kind: str
    q_rad: list[float]
    xyz_m: list[float]
    gripper_pct: float = 20.0
    grip_strength_pct: float = 60.0
    open_pct: float = 85.0
    clearance_m: float = 0.07
    dwell_s: float = 0.4

    def __post_init__(self) -> None:
        if self.kind not in VALID_POINT_KINDS:
            raise ValueError(f"Point kind must be one of {VALID_POINT_KINDS}, got {self.kind!r}.")
        q = np.asarray(self.q_rad, dtype=float).reshape(N_JOINTS)
        xyz = np.asarray(self.xyz_m, dtype=float).reshape(3)
        if not (np.all(np.isfinite(q)) and np.all(np.isfinite(xyz))):
            raise ValueError("TaughtPoint coordinates must be finite.")
        self.q_rad = [float(v) for v in q]
        self.xyz_m = [float(v) for v in xyz]
        self.gripper_pct = float(np.clip(self.gripper_pct, 0.0, 100.0))
        self.grip_strength_pct = float(np.clip(self.grip_strength_pct, 10.0, 100.0))
        self.open_pct = float(np.clip(self.open_pct, 0.0, 100.0))
        self.clearance_m = float(np.clip(self.clearance_m, 0.015, 0.25))
        self.dwell_s = float(np.clip(self.dwell_s, 0.0, 5.0))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "q_rad": self.q_rad,
            "xyz_m": self.xyz_m,
            "gripper_pct": self.gripper_pct,
            "grip_strength_pct": self.grip_strength_pct,
            "open_pct": self.open_pct,
            "clearance_m": self.clearance_m,
            "dwell_s": self.dwell_s,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaughtPoint":
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            kind=str(data["kind"]),
            q_rad=[float(v) for v in data["q_rad"]],
            xyz_m=[float(v) for v in data["xyz_m"]],
            gripper_pct=float(data.get("gripper_pct", 20.0)),
            grip_strength_pct=float(data.get("grip_strength_pct", 60.0)),
            open_pct=float(data.get("open_pct", 85.0)),
            clearance_m=float(data.get("clearance_m", 0.07)),
            dwell_s=float(data.get("dwell_s", 0.4)),
        )


@dataclass
class TeachProgram:
    """Ordered sequence of taught pick/drop/waypoint targets with floor & base settings."""

    name: str = "default_pick_place"
    points: list[TaughtPoint] = field(default_factory=list)
    base_q_rad: list[float] = field(default_factory=lambda: [float(v) for v in START_Q])
    default_clearance_m: float = 0.07
    default_open_pct: float = 85.0
    speed_scale: float = 0.85
    floor_z_m: float = 0.0
    return_to_base: bool = True
    loops: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "points": [p.to_dict() for p in self.points],
            "base_q_rad": [float(v) for v in self.base_q_rad],
            "default_clearance_m": float(self.default_clearance_m),
            "default_open_pct": float(self.default_open_pct),
            "speed_scale": float(self.speed_scale),
            "floor_z_m": float(self.floor_z_m),
            "return_to_base": bool(self.return_to_base),
            "loops": int(self.loops),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TeachProgram":
        base_q = [float(v) for v in data.get("base_q_rad", START_Q.tolist())]
        if len(base_q) != N_JOINTS:
            raise ValueError(f"base_q_rad must have {N_JOINTS} elements.")
        return cls(
            name=str(data.get("name", "default_pick_place")),
            points=[TaughtPoint.from_dict(p) for p in data.get("points", [])],
            base_q_rad=base_q,
            default_clearance_m=float(np.clip(data.get("default_clearance_m", 0.07), 0.015, 0.25)),
            default_open_pct=float(np.clip(data.get("default_open_pct", 85.0), 0.0, 100.0)),
            speed_scale=float(np.clip(data.get("speed_scale", 0.85), 0.15, 1.4)),
            floor_z_m=float(data.get("floor_z_m", 0.0)),
            return_to_base=bool(data.get("return_to_base", True)),
            loops=max(1, int(data.get("loops", 1))),
        )

    def save(self, directory: str | Path = DEFAULT_PROGRAMS_DIR) -> Path:
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{safe_program_stem(self.name)}.json"
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path_or_name: str | Path, directory: str | Path = DEFAULT_PROGRAMS_DIR) -> "TeachProgram":
        candidate = Path(path_or_name)
        if not candidate.exists():
            candidate = Path(directory) / f"{safe_program_stem(str(path_or_name))}.json"
        return cls.from_dict(json.loads(candidate.read_text(encoding="utf-8")))


def list_programs(directory: str | Path = DEFAULT_PROGRAMS_DIR) -> list[str]:
    """Return sorted saved program stems available on disk."""
    folder = Path(directory)
    if not folder.exists():
        return []
    return sorted(p.stem for p in folder.glob("*.json"))
