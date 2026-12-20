"""Full-robot geometric collision detection and clearance analysis for SO-101.

Models every physical arm link as a swept-sphere capsule derived from the
calibrated PoE/URDF geometry, checking non-adjacent self-collision, table
clearance, configurable obstacles, swept edges/trajectories, and optional
MuJoCo CAD mesh cross-checks.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .config import CollisionConfig
from .forward_kinematics import _EYE3, _HOME_P, _V, _W, _W2
from .geometry import (
    BoxObstacle,
    CapsuleObstacle,
    CollisionDetail,
    CollisionReport,
    LinkCapsule,
    Obstacle,
    SphereObstacle,
    capsule_obstacle_clearance,
    segment_box_closest,
    segment_point_closest,
    segment_segment_closest,
    segment_segment_distance,
)
from .so101_model import AXIS_POINTS, N_JOINTS

__all__ = [
    "ADJACENT_LINK_PAIRS",
    "BoxObstacle",
    "CapsuleObstacle",
    "CollisionChecker",
    "CollisionDetail",
    "CollisionReport",
    "LINK_NAMES",
    "LINK_RADII_M",
    "LinkCapsule",
    "Obstacle",
    "SphereObstacle",
    "build_link_capsules",
    "segment_box_closest",
    "segment_point_closest",
    "segment_segment_closest",
]

LINK_NAMES = ("base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper")
LINK_RADII_M = {
    "base": 0.034,
    "shoulder": 0.025,
    "upper_arm": 0.022,
    "lower_arm": 0.022,
    "wrist": 0.020,
    "gripper": 0.024,
}
ADJACENT_LINK_PAIRS = frozenset(
    {
        ("base", "shoulder"),
        ("shoulder", "upper_arm"),
        ("upper_arm", "lower_arm"),
        ("lower_arm", "wrist"),
        ("wrist", "gripper"),
    }
)

_LINK_RADII_ARR = tuple(LINK_RADII_M[n] for n in LINK_NAMES)
_NON_ADJACENT_PAIRS = tuple(
    (i, j, _LINK_RADII_ARR[i] + _LINK_RADII_ARR[j])
    for i in range(len(LINK_NAMES))
    for j in range(i + 1, len(LINK_NAMES))
    if (LINK_NAMES[i], LINK_NAMES[j]) not in ADJACENT_LINK_PAIRS
    and (LINK_NAMES[j], LINK_NAMES[i]) not in ADJACENT_LINK_PAIRS
)
_BASE_P1 = np.array([0.015, 0.0, 0.020], dtype=float)
_BASE_P2 = np.array([0.0388353, 0.0, 0.040], dtype=float)


def _fast_segment_endpoints(q: np.ndarray) -> np.ndarray:
    """Return (6, 2, 3) endpoints for the 6 link capsules without 4x4 allocations."""
    R = _EYE3
    p = np.zeros(3, dtype=float)
    segs = np.empty((6, 2, 3), dtype=float)
    segs[0, 0], segs[0, 1] = _BASE_P1, _BASE_P2
    for i in range(N_JOINTS):
        theta = float(q[i])
        s, c = math.sin(theta), math.cos(theta)
        omc = 1.0 - c
        W = _W[i]
        W2 = _W2[i]
        R_i = _EYE3 + s * W + omc * W2
        p_i = (_EYE3 * theta + omc * W + (theta - s) * W2) @ _V[i]
        p = p + R @ p_i
        R = R @ R_i
        pt = R @ AXIS_POINTS[i] + p
        segs[i + 1, 0] = pt
        if i > 0:
            segs[i, 1] = pt
    segs[5, 1] = R @ _HOME_P + p
    return segs


def _edge_fractions(steps: int) -> np.ndarray:
    """Sample fractions on [0, 1] with midpoint and endpoints checked first for early rejection."""
    fractions = np.linspace(0.0, 1.0, steps + 1)
    if len(fractions) > 2:
        order = [len(fractions) // 2, 0, len(fractions) - 1]
        seen = set(order)
        order.extend(i for i in range(len(fractions)) if i not in seen)
        fractions = fractions[order]
    return fractions


def build_link_capsules(q: np.ndarray) -> tuple[LinkCapsule, ...]:
    """Compute world-frame link capsules for the 6 physical SO-101 links at ``q``."""
    segs = _fast_segment_endpoints(q)
    return tuple(
        LinkCapsule(name=name, p1=segs[i, 0].copy(), p2=segs[i, 1].copy(), radius_m=_LINK_RADII_ARR[i])
        for i, name in enumerate(LINK_NAMES)
    )


class CollisionChecker:
    """Full-robot analytical capsule/obstacle collision checker."""

    def __init__(
        self,
        config: CollisionConfig | None = None,
        obstacles: Sequence[Obstacle] | None = None,
    ) -> None:
        self.config = config or CollisionConfig()
        self._obstacles: dict[str, Obstacle] = {}
        for obs in obstacles or ():
            self.add_obstacle(obs)
        self._mj_model = self._mj_data = self._mj_qadr = None

    @property
    def obstacles(self) -> tuple[Obstacle, ...]:
        return tuple(self._obstacles.values())

    def add_obstacle(self, obstacle: Obstacle) -> None:
        self._obstacles[obstacle.name] = obstacle

    def remove_obstacle(self, name: str) -> bool:
        return self._obstacles.pop(name, None) is not None

    def clear_obstacles(self) -> None:
        self._obstacles.clear()

    def _validate_q(self, q: np.ndarray) -> np.ndarray:
        q_arr = np.asarray(q, dtype=float).reshape(-1)
        if q_arr.shape != (N_JOINTS,) or not np.all(np.isfinite(q_arr)):
            raise ValueError(f"Expected {N_JOINTS} finite joint angles.")
        return q_arr

    def check_configuration(self, q: np.ndarray) -> CollisionReport:
        """Check self-collision, table clearance, and all environmental obstacles at ``q``."""
        q_arr = self._validate_q(q)
        capsules = build_link_capsules(q_arr)
        min_clr = float("inf")
        closest_pair = ("none", "none")
        closest_pts = (np.zeros(3), np.zeros(3))
        violations: list[CollisionDetail] = []

        def record(kind: str, pair: tuple[str, str], clr: float, pa: np.ndarray, pb: np.ndarray) -> None:
            nonlocal min_clr, closest_pair, closest_pts
            if clr < min_clr:
                min_clr, closest_pair, closest_pts = clr, pair, (pa, pb)
            if clr < self.config.safety_margin_m:
                violations.append(CollisionDetail(kind, pair, clr, pa, pb))

        for i, j, r_sum in _NON_ADJACENT_PAIRS:
            a, b = capsules[i], capsules[j]
            dist, pa, pb = segment_segment_closest(a.p1, a.p2, b.p1, b.p2)
            record("self", (a.name, b.name), dist - r_sum, pa, pb)

        z_table = self.config.table_z_m
        tip_r = self.config.gripper_tip_table_radius_m
        start_idx = 2 if tip_r is not None else 1
        for cap in capsules[start_idx:]:
            if cap.name == "gripper" and tip_r is not None:
                c1 = (cap.p1[2] - z_table) - cap.radius_m
                c2 = (cap.p2[2] - z_table) - tip_r
                pa, clr = (cap.p1, c1) if c1 <= c2 else (cap.p2, c2)
            else:
                pa = cap.p1 if cap.p1[2] <= cap.p2[2] else cap.p2
                clr = (pa[2] - z_table) - cap.radius_m
            pb = np.array([pa[0], pa[1], z_table], dtype=float)
            record("table", (cap.name, "table"), clr, pa.copy(), pb)

        for cap in capsules:
            for obs in self._obstacles.values():
                clr, pa, pb = capsule_obstacle_clearance(cap.p1, cap.p2, cap.radius_m, obs)
                record("obstacle", (cap.name, obs.name), clr, pa, pb)

        in_col = min_clr <= 0.0
        violates = min_clr < self.config.safety_margin_m
        if self.config.use_mujoco_crosscheck and not in_col:
            mj_hit, contacts = self.mujoco_contact_check(q_arr)
            if mj_hit:
                for b1, b2, cdist in contacts:
                    violations.append(CollisionDetail("mujoco_mesh", (b1, b2), cdist, np.zeros(3), np.zeros(3)))
                in_col = violates = True
                min_clr = min(min_clr, min(c[2] for c in contacts))

        return CollisionReport(in_col, violates, float(min_clr), closest_pair, closest_pts, tuple(violations), capsules)

    def is_valid(self, q: np.ndarray) -> bool:
        """Fast collision & safety-margin check without building full report objects."""
        q_arr = self._validate_q(q)
        segs = _fast_segment_endpoints(q_arr)
        margin, z_table = self.config.safety_margin_m, self.config.table_z_m

        tip_r = self.config.gripper_tip_table_radius_m
        start_idx = 2 if tip_r is not None else 1
        for idx in range(start_idx, 6):
            if idx == 5 and tip_r is not None:
                clr = min(
                    (float(segs[idx, 0, 2]) - z_table) - _LINK_RADII_ARR[idx],
                    (float(segs[idx, 1, 2]) - z_table) - tip_r,
                )
            else:
                clr = (min(float(segs[idx, 0, 2]), float(segs[idx, 1, 2])) - z_table) - _LINK_RADII_ARR[idx]
            if clr < margin:
                return False
        for obs in self._obstacles.values():
            for idx in range(6):
                clr, _, _ = capsule_obstacle_clearance(segs[idx, 0], segs[idx, 1], _LINK_RADII_ARR[idx], obs)
                if clr < margin:
                    return False
        for i, j, r_sum in _NON_ADJACENT_PAIRS:
            dist = segment_segment_distance(segs[i, 0], segs[i, 1], segs[j, 0], segs[j, 1])
            if dist - r_sum < margin:
                return False
        if self.config.use_mujoco_crosscheck and self.mujoco_contact_check(q_arr)[0]:
            return False
        return True

    def is_edge_valid(
        self, q_start: np.ndarray, q_end: np.ndarray, *, step_rad: float | None = None
    ) -> bool:
        """Fast collision & margin check for a linear joint-space edge."""
        a, b = np.asarray(q_start, dtype=float).reshape(-1), np.asarray(q_end, dtype=float).reshape(-1)
        diff = b - a
        step = self.config.edge_step_rad if step_rad is None else step_rad
        steps = max(1, int(np.ceil(float(np.linalg.norm(diff)) / step)))
        return all(self.is_valid(a + float(s) * diff) for s in _edge_fractions(steps))

    def check_edge(
        self,
        q_start: np.ndarray,
        q_end: np.ndarray,
        *,
        step_rad: float | None = None,
        stop_on_margin: bool = False,
    ) -> CollisionReport:
        """Check linear joint-space segment ``q_start -> q_end`` by dense sampling."""
        a, b = np.asarray(q_start, dtype=float).reshape(-1), np.asarray(q_end, dtype=float).reshape(-1)
        step = self.config.edge_step_rad if step_rad is None else step_rad
        steps = max(1, int(np.ceil(float(np.sum(np.abs(b - a))) / step)))
        worst: CollisionReport | None = None
        for s in _edge_fractions(steps):
            rep = self.check_configuration(a + s * (b - a))
            if worst is None or rep.min_clearance_m < worst.min_clearance_m:
                worst = rep
            if rep.in_collision or (stop_on_margin and rep.violates_margin):
                return rep
        assert worst is not None
        return worst

    def check_trajectory(
        self,
        qs: Sequence[np.ndarray] | np.ndarray,
        *,
        step_rad: float | None = None,
        stop_on_margin: bool = False,
    ) -> CollisionReport:
        """Check all waypoints and interconnecting edges of a trajectory."""
        arr = np.asarray(qs, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != N_JOINTS or len(arr) == 0:
            raise ValueError(f"Expected trajectory of shape (N, {N_JOINTS}) with N >= 1.")
        if len(arr) == 1:
            return self.check_configuration(arr[0])
        step = self.config.edge_step_rad if step_rad is None else step_rad
        worst = self.check_configuration(arr[0])
        if worst.in_collision or (stop_on_margin and worst.violates_margin):
            return worst
        for q_a, q_b in zip(arr[:-1], arr[1:]):
            diff = q_b - q_a
            steps = max(1, int(np.ceil(float(np.sum(np.abs(diff))) / step)))
            for s in _edge_fractions(steps):
                if s == 0.0:
                    continue
                rep = self.check_configuration(q_a + float(s) * diff)
                if rep.min_clearance_m < worst.min_clearance_m:
                    worst = rep
                if rep.in_collision or (stop_on_margin and rep.violates_margin):
                    return rep
        return worst

    def mujoco_contact_check(self, q: np.ndarray) -> tuple[bool, list[tuple[str, str, float]]]:
        """Run MuJoCo CAD mesh contact check on ``q`` (optional cross-verification)."""
        import mujoco

        if self._mj_model is None:
            from .so101_model import JOINT_NAMES

            self._mj_model = mujoco.MjModel.from_xml_path(self.config.scene_path)
            self._mj_data = mujoco.MjData(self._mj_model)
            self._mj_qadr = [self._mj_model.joint(n).qposadr[0] for n in JOINT_NAMES]
        assert self._mj_data is not None and self._mj_qadr is not None
        self._mj_data.qpos[:] = 0.0
        for adr, qi in zip(self._mj_qadr, q):
            self._mj_data.qpos[adr] = qi
        mujoco.mj_kinematics(self._mj_model, self._mj_data)
        mujoco.mj_collision(self._mj_model, self._mj_data)
        hits = [
            (
                self._mj_model.body(self._mj_model.geom_bodyid[c.geom1]).name,
                self._mj_model.body(self._mj_model.geom_bodyid[c.geom2]).name,
                float(c.dist),
            )
            for c in self._mj_data.contact
            if c.dist <= 0.0
        ]
        return len(hits) > 0, hits
