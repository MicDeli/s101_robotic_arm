"""Official LeRobot SO-101 3D CAD mesh manifest, MuJoCo visual kinematics, and workspace dome."""
from __future__ import annotations

import threading
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from src.so101_model import AXIS_POINTS, JOINT_LIMITS, JOINT_NAMES, N_JOINTS

ROOT = Path(__file__).resolve().parents[1]
MODEL_XML = ROOT / "models" / "so101" / "so101_new_calib.xml"
ASSETS_DIR = ROOT / "models" / "so101" / "assets"

BODY_ORDER = (
    "base",
    "shoulder",
    "upper_arm",
    "lower_arm",
    "wrist",
    "gripper",
    "moving_jaw_so101_v1",
)
BODY_LABELS = {
    "base": "Base",
    "shoulder": "Shoulder",
    "upper_arm": "Upper Arm",
    "lower_arm": "Forearm",
    "wrist": "Wrist",
    "gripper": "Gripper (Fixed)",
    "moving_jaw_so101_v1": "Moving Jaw",
}

_BODY_COLORS: dict[str, list[float]] = {
    "base": [0.78, 0.61, 0.14, 1.0],
    "shoulder": [0.95, 0.76, 0.14, 1.0],
    "upper_arm": [0.98, 0.83, 0.24, 1.0],
    "lower_arm": [0.91, 0.70, 0.12, 1.0],
    "wrist": [0.96, 0.77, 0.18, 1.0],
    "gripper": [0.98, 0.56, 0.18, 1.0],
    "moving_jaw_so101_v1": [0.13, 0.83, 0.93, 1.0],
}
_SERVO_COLOR = [0.17, 0.20, 0.26, 1.0]
_MOUNT_COLOR = [0.24, 0.29, 0.36, 1.0]

_ALLOWED_STLS = frozenset(p.name for p in ASSETS_DIR.glob("*.stl"))


def resolve_stl_path(filename: str) -> Path:
    """Safely resolve a mesh STL filename strictly inside ``models/so101/assets/``."""
    if not filename or "/" in filename or "\\" in filename or ".." in filename or filename not in _ALLOWED_STLS:
        raise KeyError(f"Unknown STL mesh: {filename!r}")
    return ASSETS_DIR / filename


def _color_for_part(body: str, mesh_name: str) -> list[float]:
    if "sts3215" in mesh_name:
        return list(_SERVO_COLOR)
    if "waveshare_mounting_plate" in mesh_name:
        return list(_MOUNT_COLOR)
    return list(_BODY_COLORS.get(body, [0.9, 0.75, 0.2, 1.0]))


def _parse_floats(text: str | None, default: list[float]) -> list[float]:
    return [float(x) for x in text.split()] if text else list(default)


def parse_visual_geoms(xml_path: Path = MODEL_XML) -> list[dict[str, Any]]:
    """Extract all visual STL geoms and their local body transforms from the SO-101 MJCF."""
    root = ET.parse(xml_path).getroot()
    world = root.find("worldbody")
    if world is None:
        return []
    geoms: list[dict[str, Any]] = []

    def walk(body_el: ET.Element) -> None:
        bname = body_el.attrib.get("name", "")
        for g in body_el.findall("geom"):
            if g.attrib.get("class") != "visual" or g.attrib.get("type") != "mesh":
                continue
            mesh = g.attrib.get("mesh", "")
            stl = f"{mesh}.stl"
            if stl not in _ALLOWED_STLS:
                continue
            geoms.append({
                "body": bname,
                "mesh": mesh,
                "file": stl,
                "pos": _parse_floats(g.attrib.get("pos"), [0.0, 0.0, 0.0]),
                "quat": _parse_floats(g.attrib.get("quat"), [1.0, 0.0, 0.0, 0.0]),
                "color": _color_for_part(bname, mesh),
            })
        for child in body_el.findall("body"):
            walk(child)

    for top in world.findall("body"):
        walk(top)
    return geoms


class SO101VisualKinematics:
    """Thread-safe MuJoCo visual kinematics and 3D workspace dome generator."""

    def __init__(self, xml_path: Path = MODEL_XML) -> None:
        self._lock = threading.Lock()
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.qadr = [int(self.model.joint(n).qposadr[0]) for n in JOINT_NAMES]
        self.grip_qadr = int(self.model.joint("gripper").qposadr[0])
        self.grip_range = self.model.jnt_range[self.model.joint("gripper").id].copy()
        self.body_ids = {name: int(self.model.body(name).id) for name in BODY_ORDER}
        self.ee_site_id = int(self.model.site("gripperframe").id)
        self.geoms = parse_visual_geoms(xml_path)
        self._dome_cache: dict[tuple[float, tuple[float, ...]], dict[str, Any]] = {}

    def compute_body_poses(self, q_rad: np.ndarray, gripper_pct: float = 50.0) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return (body_poses, ee_pose) for all 7 CAD bodies including the moving gripper jaw."""
        q_arr = np.asarray(q_rad, dtype=float).reshape(N_JOINTS)
        g_lo, g_hi = float(self.grip_range[0]), float(self.grip_range[1])
        g_rad = g_lo + (float(np.clip(gripper_pct, 0.0, 100.0)) / 100.0) * (g_hi - g_lo)
        with self._lock:
            self.data.qpos[:] = 0.0
            for adr, val in zip(self.qadr, q_arr):
                self.data.qpos[adr] = val
            self.data.qpos[self.grip_qadr] = g_rad
            mujoco.mj_kinematics(self.model, self.data)
            poses = {
                name: {
                    "pos": [round(float(v), 5) for v in self.data.xpos[bid]],
                    "quat": [round(float(v), 5) for v in self.data.xquat[bid]],
                }
                for name, bid in self.body_ids.items()
            }
            ee = {
                "pos": [round(float(v), 5) for v in self.data.site_xpos[self.ee_site_id]],
                "xmat": [round(float(v), 5) for v in self.data.site_xmat[self.ee_site_id]],
            }
        return poses, ee

    def compute_workspace_dome(
        self, joint_limits_rad: np.ndarray | None = None, floor_z_m: float = 0.0
    ) -> dict[str, Any]:
        """Compute the revolved 3D configuration-space outer dome clipped at ``floor_z_m``."""
        lims = JOINT_LIMITS if joint_limits_rad is None else np.asarray(joint_limits_rad, dtype=float)
        key = (round(float(floor_z_m), 4), tuple(round(float(v), 3) for v in lims.ravel()))
        cached = self._dome_cache.get(key)
        if cached is not None:
            return cached

        pan_x, pan_y = float(AXIS_POINTS[0, 0]), float(AXIS_POINTS[0, 1])
        sh_z = float(AXIS_POINTS[1, 2])
        q1_vals = np.linspace(float(lims[1, 0]), float(lims[1, 1]), 18)
        q2_vals = np.linspace(float(lims[2, 0]), float(lims[2, 1]), 18)
        q3_vals = np.linspace(float(lims[3, 0]), float(lims[3, 1]), 6)

        pts_r: list[float] = []
        pts_z: list[float] = []
        with self._lock:
            self.data.qpos[:] = 0.0
            self.data.qpos[self.qadr[0]] = 0.0
            self.data.qpos[self.qadr[4]] = 0.0
            for q1 in q1_vals:
                self.data.qpos[self.qadr[1]] = float(q1)
                for q2 in q2_vals:
                    self.data.qpos[self.qadr[2]] = float(q2)
                    for q3 in q3_vals:
                        self.data.qpos[self.qadr[3]] = float(q3)
                        mujoco.mj_kinematics(self.model, self.data)
                        p = self.data.site_xpos[self.ee_site_id]
                        if float(p[2]) >= floor_z_m - 0.01:
                            pts_r.append(float(p[0]) - pan_x)
                            pts_z.append(float(p[2]))

        r_arr = np.asarray(pts_r, dtype=float)
        z_arr = np.asarray(pts_z, dtype=float)
        elev = np.arctan2(z_arr - sh_z, r_arr)
        rad = np.hypot(r_arr, z_arr - sh_z)

        # Bin elevation angle to extract a smooth outer shell profile (r, z).
        bins = np.linspace(float(np.min(elev)), float(np.max(elev)), 24)
        profile: list[tuple[float, float]] = []
        for a, b in zip(bins[:-1], bins[1:]):
            mask = (elev >= a) & (elev <= b)
            if np.any(mask):
                idx = int(np.argmax(rad[mask]))
                rr = float(r_arr[mask][idx])
                zz = float(z_arr[mask][idx])
                if zz >= floor_z_m:
                    profile.append((rr, zz))
        # Ensure clean profile ordering by elevation angle and floor contact endpoints.
        if len(profile) < 3:
            profile = [(0.42, floor_z_m), (0.40, 0.25), (0.0, 0.45)]
        max_r = max(p[0] for p in profile)
        if profile[0][1] > floor_z_m + 0.005:
            profile.insert(0, (profile[0][0], floor_z_m))
        if profile[-1][1] > floor_z_m + 0.005 and profile[-1][0] < 0.0:
            profile.append((profile[-1][0], floor_z_m))

        pan_min, pan_max = float(lims[0, 0]), float(lims[0, 1])
        n_az = 28
        az = np.linspace(pan_min, pan_max, n_az)

        def to_xyz(r: float, z: float, phi: float) -> list[float]:
            # shoulder_pan rotates about (0, 0, -1) at (pan_x, pan_y).
            return [round(pan_x + r * float(np.cos(phi)), 4), round(pan_y - r * float(np.sin(phi)), 4), round(z, 4)]

        surface: list[float] = []
        wire: list[float] = []
        n_prof = len(profile)
        for i in range(n_prof - 1):
            r0, z0 = profile[i]
            r1, z1 = profile[i + 1]
            for j in range(n_az - 1):
                p00 = to_xyz(r0, z0, az[j])
                p01 = to_xyz(r0, z0, az[j + 1])
                p10 = to_xyz(r1, z1, az[j])
                p11 = to_xyz(r1, z1, az[j + 1])
                surface.extend(p00 + p01 + p11 + p00 + p11 + p10)

        # Latitude rings (every 3rd profile station + floor edge).
        lat_indices = sorted(set(list(range(0, n_prof, 3)) + [n_prof - 1]))
        for i in lat_indices:
            r, z = profile[i]
            for j in range(n_az - 1):
                wire.extend(to_xyz(r, z, az[j]) + to_xyz(r, z, az[j + 1]))

        # Longitude meridians (every 4th azimuth + exact pan limits).
        mer_indices = sorted(set(list(range(0, n_az, 4)) + [n_az - 1]))
        for j in mer_indices:
            for i in range(n_prof - 1):
                wire.extend(to_xyz(profile[i][0], profile[i][1], az[j]) + to_xyz(profile[i + 1][0], profile[i + 1][1], az[j]))

        # Floor boundary ring closing the sector at z = floor_z_m.
        r_floor = max(0.05, max_r)
        for j in range(n_az - 1):
            wire.extend(to_xyz(r_floor, floor_z_m, az[j]) + to_xyz(r_floor, floor_z_m, az[j + 1]))
        wire.extend(to_xyz(0.0, floor_z_m, pan_min) + to_xyz(r_floor, floor_z_m, pan_min))
        wire.extend(to_xyz(0.0, floor_z_m, pan_max) + to_xyz(r_floor, floor_z_m, pan_max))

        result = {
            "surface_positions": surface,
            "wire_lines": wire,
            "floor_z_m": float(floor_z_m),
            "pan_range_deg": [round(float(np.rad2deg(pan_min)), 1), round(float(np.rad2deg(pan_max)), 1)],
            "max_radius_m": round(float(r_floor), 4),
            "max_height_m": round(float(max(p[1] for p in profile)), 4),
        }
        self._dome_cache[key] = result
        return result
