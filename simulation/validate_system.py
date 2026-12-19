"""Stage 2 full-system validation in MuJoCo for the SO-101 control architecture.

Validates:
1. Multiple starting and target configurations (Mode A & Mode C)
2. RRT* obstacle avoidance (Mode B) + 3D visualization
3. Joint-limit boundaries
4. Near-singular configurations & manipulability metrics
5. Payload variations (0 kg, 0.15 kg feasible, 2.0 kg rejected)
6. Gravity compensation feedforward comparison
7. Injected mechanical tracking disturbances (temporary recovery vs persistent stop)
8. Motor torque saturation detection & anti-windup
9. Safe stopping & explicit fault recovery

Outputs:
- results/data/sim_validation_summary.json
- results/data/sim_rrt_trace.csv
- results/figures/sim_rrt_obstacle_avoidance.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulation.mujoco_backend import MujocoBackend  # noqa: E402
from src.collision import BoxObstacle, SphereObstacle  # noqa: E402
from src.compensation import CompensationProfile, GravityCompensationFeedforward  # noqa: E402
from src.config import PayloadConfig, RobotSystemConfig  # noqa: E402
from src.controller import RobotController  # noqa: E402
from src.forward_kinematics import forward_kinematics_pose  # noqa: E402
from src.jacobian import min_singular_value  # noqa: E402
from src.so101_model import JOINT_LIMITS, N_JOINTS, START_Q  # noqa: E402
from tools.visualize_scene import render_scene  # noqa: E402


def run_all_scenarios() -> dict:
    results: dict[str, dict] = {}
    cfg = RobotSystemConfig()
    cfg.planner.max_iterations = 800

    # 1. Multi-target Mode A (direct joint) & Mode C (Cartesian IK)
    backend = MujocoBackend(START_Q)
    ctrl = RobotController(backend, cfg, realtime=False)
    q_targets = [
        np.array([0.45, -0.55, 0.75, -0.30, 0.40]),
        np.array([-0.35, -0.35, 0.55, -0.25, -0.40]),
    ]
    multi_ok = True
    multi_errs = []
    for qt in q_targets:
        res_j = ctrl.move_joints_direct(qt, hold_s=0.3)
        assert res_j.success and res_j.metrics is not None, res_j.message
        multi_errs.append(float(res_j.metrics.cartesian_rms_error_m))
        p_t, _ = forward_kinematics_pose(START_Q)
        res_c = ctrl.move_cartesian(p_t, hold_s=0.3)
        assert res_c.success and res_c.metrics is not None, res_c.message
        multi_errs.append(float(res_c.metrics.cartesian_rms_error_m))
    assert multi_ok
    results["1_multi_target_modes_a_c"] = {"passed": True, "rms_errors_m": multi_errs}

    # 2. Obstacle avoidance with RRT* + 3D visualization + CSV trace
    q_obs_start = np.array([0.75, -0.40, 0.60, -0.30, 0.0])
    q_obs_goal = np.array([-0.75, -0.40, 0.60, -0.30, 0.0])
    backend.reset(q_obs_start)
    ctrl = RobotController(backend, cfg, realtime=False)
    p_mid, _ = forward_kinematics_pose(0.5 * (q_obs_start + q_obs_goal))
    ctrl.collision.add_obstacle(SphereObstacle("sim_pillar", tuple(p_mid), 0.07))
    res_rrt = ctrl.move_joints_rrt(q_obs_goal, hold_s=0.3)
    assert res_rrt.success and res_rrt.trajectory is not None
    assert res_rrt.metrics.min_collision_clearance_m >= cfg.collision.safety_margin_m - 1e-4

    fig_path = ROOT / "results" / "figures" / "sim_rrt_obstacle_avoidance.png"
    render_scene(
        ctrl.collision,
        q_obs_goal,
        trajectory=res_rrt.trajectory.positions,
        output_path=fig_path,
        title="Stage 2 MuJoCo RRT* Obstacle Avoidance",
    )
    ctrl.metrics.save_csv(ROOT / "results" / "data" / "sim_rrt_trace.csv")
    results["2_obstacle_avoidance_rrt"] = {
        "passed": True,
        "min_clearance_mm": round(res_rrt.metrics.min_collision_clearance_m * 1000.0, 2),
        "planning_time_s": round(res_rrt.metrics.planning_time_s, 3),
        "figure": str(fig_path.relative_to(ROOT)),
    }

    # 3. Joint-limit boundary handling
    q_over_limit = np.array([JOINT_LIMITS[0, 1] + 0.15, -0.4, 0.6, -0.3, 0.0])
    res_lim_bad = ctrl.move_joints_direct(q_over_limit)
    assert not res_lim_bad.success
    q_near_limit = np.array([JOINT_LIMITS[0, 1] - 0.03, -0.4, 0.6, -0.3, 0.0])
    backend.reset(START_Q)
    ctrl = RobotController(backend, cfg, realtime=False)
    res_lim_ok = ctrl.move_joints_direct(q_near_limit, hold_s=0.2)
    assert res_lim_ok.success
    results["3_joint_limit_boundaries"] = {
        "passed": True,
        "rejected_out_of_limits": True,
        "min_margin_deg": round(float(np.rad2deg(res_lim_ok.metrics.min_joint_limit_margin_rad)), 2),
    }

    # 4. Near-singular configuration check (arm stretched straight horizontally)
    q_stretch = np.array([0.0, 0.0, -1.55, 0.0, 0.0])
    s_min_stretch = min_singular_value(q_stretch)
    s_min_nominal = min_singular_value(START_Q)
    assert s_min_stretch < s_min_nominal
    backend.reset(START_Q)
    ctrl = RobotController(backend, cfg, realtime=False)
    res_sing = ctrl.move_joints_direct(q_stretch, hold_s=0.2)
    assert res_sing.success, res_sing.message
    results["4_near_singular_config"] = {
        "passed": True,
        "sigma_min_stretch": round(s_min_stretch, 4),
        "sigma_min_nominal": round(s_min_nominal, 4),
    }

    # 5. Payload variations (0 kg, 0.15 kg, 2.0 kg overload)
    backend.reset(START_Q)
    ctrl = RobotController(backend, cfg, realtime=False)
    ctrl.dynamics.set_payload(PayloadConfig(mass_kg=0.0))
    tau_empty = float(np.max(np.abs(ctrl.dynamics.gravity_torque(np.zeros(N_JOINTS)))))
    ctrl.dynamics.set_payload(PayloadConfig(mass_kg=0.15, com_local_m=(0.0, 0.0, 0.02)))
    tau_light = float(np.max(np.abs(ctrl.dynamics.gravity_torque(np.zeros(N_JOINTS)))))
    res_light = ctrl.move_joints_direct(np.array([0.1, -0.3, 0.5, -0.2, 0.2]), hold_s=0.2)
    assert res_light.success and tau_light > tau_empty

    ctrl.dynamics.set_payload(PayloadConfig(mass_kg=2.0))
    res_overload = ctrl.move_joints_direct(START_Q)
    assert not res_overload.success
    ctrl.dynamics.set_payload(PayloadConfig(mass_kg=0.0))
    results["5_payload_variations"] = {
        "passed": True,
        "tau_0kg_nm": round(tau_empty, 4),
        "tau_0_15kg_nm": round(tau_light, 4),
        "overload_2kg_rejected": True,
    }

    # 6. Gravity compensation feedforward comparison (soft actuator simulation)
    profile = CompensationProfile.load(ROOT / "config" / "miqi_bot.compensation.json")
    def run_hold_sag(enable_comp: bool) -> float:
        b = MujocoBackend(np.zeros(N_JOINTS))
        # Soften MuJoCo kp to emulate physical STS3215 compliance (~20 N*m/rad).
        b.model.actuator_gainprm[b.act_ids, 0] = 20.0
        b.model.actuator_biasprm[b.act_ids, 1] = -20.0
        c = RobotSystemConfig()
        c.feedback.kp_outer = 0.0
        c.feedback.ki_outer = 0.0
        ctrl_local = RobotController(b, c, realtime=False)
        ff = GravityCompensationFeedforward(ctrl_local.dynamics, profile, enabled=enable_comp)
        ctrl_local.feedback.compensation = ff
        res = ctrl_local.move_joints_direct(np.array([0.0, -0.2, 0.3, -0.1, 0.0]), hold_s=0.6)
        return float(res.metrics.position_holding_error_m)

    sag_no_comp = run_hold_sag(False)
    sag_with_comp = run_hold_sag(True)
    assert sag_with_comp < sag_no_comp
    results["6_gravity_compensation"] = {
        "passed": True,
        "hold_error_no_comp_mm": round(sag_no_comp * 1000.0, 2),
        "hold_error_with_comp_mm": round(sag_with_comp * 1000.0, 2),
    }

    # 7. Tracking disturbance (temporary recovery vs persistent position loss stop)
    backend.reset(START_Q)
    cfg_dist = RobotSystemConfig()
    cfg_dist.feedback.joint_error_warn_rad = np.deg2rad(3.0)
    cfg_dist.feedback.joint_error_fault_rad = np.deg2rad(10.0)
    cfg_dist.feedback.disturbance_window_s = 0.25
    cfg_dist.feedback.persistent_loss_s = 0.60
    ctrl = RobotController(backend, cfg_dist, realtime=False)
    backend.set_disturbance(1, -2.5, 0.2, 0.35)  # brief disturbance
    res_temp_dist = ctrl.move_joints_direct(np.array([0.2, -0.2, 0.4, -0.2, 0.3]), hold_s=0.4)
    assert res_temp_dist.success

    backend.reset(START_Q)
    ctrl = RobotController(backend, cfg_dist, realtime=False)
    backend.set_disturbance(1, -6.0, 0.1, 3.0)  # sustained strong disturbance -> safe stop
    res_pers_dist = ctrl.move_joints_direct(np.array([0.2, -0.2, 0.4, -0.2, 0.3]), hold_s=0.4)
    assert not res_pers_dist.success and res_pers_dist.faulted
    results["7_tracking_disturbances"] = {
        "passed": True,
        "temporary_disturbance_recovered": True,
        "persistent_disturbance_stopped": True,
    }

    # 8. Motor saturation simulation
    backend.reset(START_Q)
    ctrl = RobotController(backend, cfg_dist, realtime=False)
    backend.set_torque_cap(0.08)  # deliberately below gravity holding torque
    res_sat = ctrl.move_joints_direct(np.array([0.0, -0.1, 0.2, 0.0, 0.0]), hold_s=0.4)
    assert not res_sat.success
    assert any(r.status.value == "motor_saturation" for r in ctrl.feedback.history)
    results["8_motor_saturation"] = {"passed": True, "detected_motor_saturation": True}

    # 9. Safe stopping on comm loss & fault recovery
    backend.reset(START_Q)
    ctrl = RobotController(backend, cfg, realtime=False)
    backend.set_comm_drop(0.2, 1.0)
    res_comm = ctrl.move_joints_direct(np.array([0.3, -0.4, 0.6, -0.3, 0.5]), hold_s=0.2)
    assert not res_comm.success
    assert backend.is_torque_enabled()  # comm loss holds position, does NOT drop arm!
    backend.set_comm_drop(-1.0, -1.0)  # restore comm
    state_ok = ctrl.read_state()
    rec_ok, rec_msg = ctrl.safety.recover(state_ok)
    assert rec_ok
    results["9_safe_stop_and_recovery"] = {"passed": True, "torque_preserved_on_comm_loss": True, "recovery_msg": rec_msg}

    out_json = ROOT / "results" / "data" / "sim_validation_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def main() -> None:
    summary = run_all_scenarios()
    print(json.dumps(summary, indent=2))
    print("PASS: all 9 Stage 2 MuJoCo validation scenarios passed.")


if __name__ == "__main__":
    main()
