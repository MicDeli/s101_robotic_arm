"""Geometric obstacle primitives and exact segment distance queries for SO-101 collision checking."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LinkCapsule:
    """World-frame capsule representing a robot link."""

    name: str
    p1: np.ndarray
    p2: np.ndarray
    radius_m: float


@dataclass(frozen=True)
class SphereObstacle:
    """Spherical obstacle in the base frame."""

    name: str
    center_m: tuple[float, float, float]
    radius_m: float

    def __post_init__(self) -> None:
        c = np.asarray(self.center_m, dtype=float)
        if c.shape != (3,) or not np.all(np.isfinite(c)):
            raise ValueError("SphereObstacle center_m must be 3 finite floats.")
        if not np.isfinite(self.radius_m) or self.radius_m <= 0.0:
            raise ValueError("SphereObstacle radius_m must be positive.")


@dataclass(frozen=True)
class BoxObstacle:
    """Axis-aligned box obstacle in the base frame."""

    name: str
    min_corner_m: tuple[float, float, float]
    max_corner_m: tuple[float, float, float]

    def __post_init__(self) -> None:
        lo = np.asarray(self.min_corner_m, dtype=float)
        hi = np.asarray(self.max_corner_m, dtype=float)
        if lo.shape != (3,) or hi.shape != (3,) or not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
            raise ValueError("BoxObstacle corners must be 3 finite floats.")
        if np.any(lo >= hi):
            raise ValueError("BoxObstacle requires min_corner_m < max_corner_m on all axes.")


@dataclass(frozen=True)
class CapsuleObstacle:
    """Capsule obstacle in the base frame."""

    name: str
    p1_m: tuple[float, float, float]
    p2_m: tuple[float, float, float]
    radius_m: float

    def __post_init__(self) -> None:
        p1 = np.asarray(self.p1_m, dtype=float)
        p2 = np.asarray(self.p2_m, dtype=float)
        if p1.shape != (3,) or p2.shape != (3,) or not (np.all(np.isfinite(p1)) and np.all(np.isfinite(p2))):
            raise ValueError("CapsuleObstacle endpoints must be 3 finite floats.")
        if not np.isfinite(self.radius_m) or self.radius_m <= 0.0:
            raise ValueError("CapsuleObstacle radius_m must be positive.")


Obstacle = SphereObstacle | BoxObstacle | CapsuleObstacle


@dataclass(frozen=True)
class CollisionDetail:
    """Detailed collision or margin-violation record."""

    kind: str  # "self", "table", "obstacle", "mujoco_mesh"
    pair: tuple[str, str]
    clearance_m: float
    point_a_m: np.ndarray
    point_b_m: np.ndarray


@dataclass(frozen=True)
class CollisionReport:
    """Complete collision check outcome for a configuration, edge, or trajectory."""

    in_collision: bool
    violates_margin: bool
    min_clearance_m: float
    closest_pair: tuple[str, str]
    closest_points_m: tuple[np.ndarray, np.ndarray]
    violations: tuple[CollisionDetail, ...]
    link_capsules: tuple[LinkCapsule, ...]


def segment_segment_distance(
    p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray
) -> float:
    """Return Euclidean distance between two 3D segments using zero-allocation scalar math."""
    p1x, p1y, p1z = float(p1[0]), float(p1[1]), float(p1[2])
    p2x, p2y, p2z = float(p2[0]), float(p2[1]), float(p2[2])
    d1x, d1y, d1z = float(q1[0]) - p1x, float(q1[1]) - p1y, float(q1[2]) - p1z
    d2x, d2y, d2z = float(q2[0]) - p2x, float(q2[1]) - p2y, float(q2[2]) - p2z
    rx, ry, rz = p1x - p2x, p1y - p2y, p1z - p2z
    a = d1x * d1x + d1y * d1y + d1z * d1z
    e = d2x * d2x + d2y * d2y + d2z * d2z
    f = d2x * rx + d2y * ry + d2z * rz

    if a <= 1e-12 and e <= 1e-12:
        return math.sqrt(rx * rx + ry * ry + rz * rz)
    if a <= 1e-12:
        s = 0.0
        t = 0.0 if f <= 0.0 else (1.0 if f >= e else f / e)
    else:
        c = d1x * rx + d1y * ry + d1z * rz
        if e <= 1e-12:
            t = 0.0
            s = 0.0 if -c <= 0.0 else (1.0 if -c >= a else -c / a)
        else:
            b = d1x * d2x + d1y * d2y + d1z * d2z
            denom = a * e - b * b
            if denom > 1e-12:
                sv = (b * f - c * e) / denom
                s = 0.0 if sv <= 0.0 else (1.0 if sv >= 1.0 else sv)
            else:
                s = 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = 0.0 if -c <= 0.0 else (1.0 if -c >= a else -c / a)
            elif t > 1.0:
                t = 1.0
                num = b - c
                s = 0.0 if num <= 0.0 else (1.0 if num >= a else num / a)

    dx = rx + s * d1x - t * d2x
    dy = ry + s * d1y - t * d2y
    dz = rz + s * d1z - t * d2z
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def segment_segment_closest(
    p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return (distance, closest_on_seg1, closest_on_seg2)."""
    p1x, p1y, p1z = float(p1[0]), float(p1[1]), float(p1[2])
    p2x, p2y, p2z = float(p2[0]), float(p2[1]), float(p2[2])
    d1x, d1y, d1z = float(q1[0]) - p1x, float(q1[1]) - p1y, float(q1[2]) - p1z
    d2x, d2y, d2z = float(q2[0]) - p2x, float(q2[1]) - p2y, float(q2[2]) - p2z
    rx, ry, rz = p1x - p2x, p1y - p2y, p1z - p2z
    a = d1x * d1x + d1y * d1y + d1z * d1z
    e = d2x * d2x + d2y * d2y + d2z * d2z
    f = d2x * rx + d2y * ry + d2z * rz

    if a <= 1e-12 and e <= 1e-12:
        return math.sqrt(rx * rx + ry * ry + rz * rz), p1.copy(), p2.copy()
    if a <= 1e-12:
        s = 0.0
        t = 0.0 if f <= 0.0 else (1.0 if f >= e else f / e)
    else:
        c = d1x * rx + d1y * ry + d1z * rz
        if e <= 1e-12:
            t = 0.0
            s = 0.0 if -c <= 0.0 else (1.0 if -c >= a else -c / a)
        else:
            b = d1x * d2x + d1y * d2y + d1z * d2z
            denom = a * e - b * b
            if denom > 1e-12:
                sv = (b * f - c * e) / denom
                s = 0.0 if sv <= 0.0 else (1.0 if sv >= 1.0 else sv)
            else:
                s = 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = 0.0 if -c <= 0.0 else (1.0 if -c >= a else -c / a)
            elif t > 1.0:
                t = 1.0
                num = b - c
                s = 0.0 if num <= 0.0 else (1.0 if num >= a else num / a)

    c1x, c1y, c1z = p1x + s * d1x, p1y + s * d1y, p1z + s * d1z
    c2x, c2y, c2z = p2x + t * d2x, p2y + t * d2y, p2z + t * d2z
    dx, dy, dz = c1x - c2x, c1y - c2y, c1z - c2z
    return (
        math.sqrt(dx * dx + dy * dy + dz * dz),
        np.array([c1x, c1y, c1z], dtype=float),
        np.array([c2x, c2y, c2z], dtype=float),
    )


def segment_point_closest(
    p1: np.ndarray, q1: np.ndarray, pt: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return (distance, closest_on_segment, pt)."""
    d = q1 - p1
    denom = float(d @ d)
    s = float(np.clip(((pt - p1) @ d) / denom, 0.0, 1.0)) if denom > 1e-12 else 0.0
    c1 = p1 + s * d
    return float(np.linalg.norm(c1 - pt)), c1, pt.copy()


def segment_box_closest(
    p1: np.ndarray, q1: np.ndarray, box_min: np.ndarray, box_max: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return exact (distance, closest_on_segment, closest_on_box) for an AABB."""
    d = q1 - p1
    bps = [0.0, 1.0]
    for axis in range(3):
        da = float(d[axis])
        if abs(da) > 1e-12:
            for bound in (float(box_min[axis]), float(box_max[axis])):
                s = (bound - float(p1[axis])) / da
                if 0.0 < s < 1.0:
                    bps.append(s)
    bps.sort()

    candidates = [0.0, 1.0]
    for a, b in zip(bps[:-1], bps[1:]):
        if b - a <= 1e-12:
            continue
        mid = p1 + 0.5 * (a + b) * d
        denom = numer = 0.0
        for axis in range(3):
            if mid[axis] < box_min[axis]:
                denom += d[axis] * d[axis]
                numer += d[axis] * (p1[axis] - box_min[axis])
            elif mid[axis] > box_max[axis]:
                denom += d[axis] * d[axis]
                numer += d[axis] * (p1[axis] - box_max[axis])
        if denom > 1e-12:
            candidates.append(float(min(max(-numer / denom, a), b)))
        candidates.append(a)

    s_arr = np.asarray(candidates, dtype=float)[:, None]
    pts = p1[None, :] + s_arr * d[None, :]
    clamped = np.clip(pts, box_min[None, :], box_max[None, :])
    dists_sq = np.sum((pts - clamped) ** 2, axis=1)
    idx = int(np.argmin(dists_sq))
    return float(np.sqrt(dists_sq[idx])), pts[idx], clamped[idx]


def capsule_obstacle_clearance(
    p1: np.ndarray, p2: np.ndarray, radius_m: float, obs: Obstacle
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return signed (clearance_m, closest_on_link, closest_on_obstacle)."""
    if isinstance(obs, SphereObstacle):
        dist, pa, pb = segment_point_closest(p1, p2, np.asarray(obs.center_m, dtype=float))
        return dist - (radius_m + obs.radius_m), pa, pb
    if isinstance(obs, BoxObstacle):
        lo = np.asarray(obs.min_corner_m, dtype=float)
        hi = np.asarray(obs.max_corner_m, dtype=float)
        dist, pa, pb = segment_box_closest(p1, p2, lo, hi)
        return dist - radius_m, pa, pb
    if isinstance(obs, CapsuleObstacle):
        o1 = np.asarray(obs.p1_m, dtype=float)
        o2 = np.asarray(obs.p2_m, dtype=float)
        dist, pa, pb = segment_segment_closest(p1, p2, o1, o2)
        return dist - (radius_m + obs.radius_m), pa, pb
    raise TypeError(f"Unsupported obstacle type: {type(obs)}")
