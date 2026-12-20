# LeRobot SO-101 – IK-based Cartesian Control

**Team members:**
  Palaniappan Apurva,
  Adrah Michael,
  Karmacharya Harjit,


Course project for *Introduction to Robotic Manipulation*: kinematic modelling, inverse kinematics and Cartesian control of a LeRobot SO-101 arm, validated in MuJoCo and demonstrated on hardware.

**Status:**  
Phase 1 (kinematic model + forward kinematics + validation) complete.  
Phase 2 (Manipulator Jacobian + DLS inverse kinematics + MuJoCo validation) complete.  
Phase 3+ (physics-aware modular dynamics, outer-loop supervision, 5D RRT\* planning, full-robot collision avoidance, 6-servo state estimation, jerk/torque-bounded trajectory execution, centralized safety management, and hardware validation) complete.

## Setup

```bash
# Python 3.12 (e.g. via Miniforge / lerobot environment)
conda create -n lerobot_ik python=3.12 -y && conda activate lerobot_ik
pip install -r requirements.txt
# Hardware execution additionally requires lerobot >= 0.6.2 and feetech-servo-sdk
```

The official SO-101 model (URDF, MuJoCo XML, meshes) is included in `models/so101/`
(source: TheRobotStudio/SO-ARM100, `Simulation/SO101`).

## Run

```bash
pytest tests -v                                                    # Stage 1 unit & integration tests (51 tests)
python simulation/validate_system.py                               # Stage 2 full-system MuJoCo validation (9 scenarios)
python simulation/validate_fk_mujoco.py                            # FK vs MuJoCo
python simulation/validate_jacobian_fd.py                          # Jacobian vs finite differences
python simulation/validate_ik_mujoco.py                            # DLS IK vs MuJoCo
python simulation/figure_eight_demo.py                             # MuJoCo figure-eight demo
python tools/visualize_scene.py                                    # 3D collision & clearance visualization

# Hardware (use lerobot conda env with PYTHONPATH=".")
python -m hardware.lerobot_demo --dry-run                          # offline check (no hardware)
python -m hardware.lerobot_demo --port COM10 --id miqi_bot --telemetry     # read-only 6-servo snapshot
python -m hardware.lerobot_demo --port COM10 --id miqi_bot --interactive   # Mode D interactive CLI (XYZ executes directly)
python -m hardware.figure_eight_hardware --port COM10 --id miqi_bot        # physical figure-eight demo
python -m hardware.validate_hardware --port COM10 --id miqi_bot            # Stage 3 stepped hardware validation
python -m web.app --host 127.0.0.1 --port 5000                             # Teach & Follow Flask Web UI (Sim or Hardware)
```

## Modular Software Architecture

Core robotics math, planning, estimation, feedback, trajectory timing, and safety live in `src/` with **zero serial/hardware imports**. Hardware bus I/O (`hardware/bus_interface.py`) and MuJoCo physics (`simulation/mujoco_backend.py`) implement the `RobotBackend` protocol and are injected into `RobotController`.

```mermaid
flowchart TD
    CLI["hardware/lerobot_demo.py, figure_eight_hardware.py & validate_hardware.py"] --> CTRL["src/controller.py (RobotController)"]
    SIM["simulation/mujoco_backend.py (MujocoBackend)"] --> CTRL
    HW["hardware/bus_interface.py + bulk_read.py"] --> CTRL

    CTRL --> EXEC["src/executor.py & interactive_cli.py"]
    CTRL --> EST["src/state_estimator.py & robot_state.py"]
    CTRL --> DYN["src/dynamics.py"]
    CTRL --> COL["src/collision.py & geometry.py"]
    CTRL --> RRT["src/rrt_star.py"]
    CTRL --> TRAJ["src/trajectory.py & spline_timing.py"]
    CTRL --> FB["src/feedback_controller.py"]
    CTRL --> SAF["src/safety.py"]
    CTRL --> MET["src/metrics.py"]

    EST --> FK["src/forward_kinematics.py"]
    RRT --> COL
    RRT --> JAC["src/jacobian.py"]
    RRT --> DYN
    TRAJ --> IK["src/inverse_kinematics.py"]
    TRAJ --> PROF["src/motion_profiles.py"]
    TRAJ --> DYN
    TRAJ --> COL
    FB --> COMP["src/compensation.py"]
    COMP --> DYN
    DYN --> STS["src/sts3215.py"]
    SAF --> COL
    SAF --> DYN
    SAF --> FB

    CFG["src/config.py & config/miqi_bot.compensation.json"] --> CTRL
    MDL["src/so101_model.py"] --> FK
    MDL --> JAC
    MDL --> IK
```

## Layout & Module Responsibilities

| Path | Responsibility |
|---|---|
| `src/config.py` | Centralized, JSON-serializable dataclasses (`RobotSystemConfig`) for all subsystems |
| `src/so101_model.py` | PoE parameters: screw axes, home pose, `START_Q`, joint names, and joint limits |
| `src/forward_kinematics.py` | `forward_kinematics(q)`, `forward_kinematics_pose(q)`, `joint_frames(q)`, `within_joint_limits(q)` |
| `src/jacobian.py` | `geometric_jacobian(q)` (6×5), `min_singular_value(q)`, `manipulability(q)` |
| `src/inverse_kinematics.py` | `inverse_kinematics(target, q0, ...)` (DLS), `IKResult` |
| `src/sts3215.py` | Voltage-interpolated Feetech STS3215-C001 datasheet ratings (`6.0–7.4 V`) and speed-torque envelope |
| `src/dynamics.py` | `SO101Dynamics`: decomposed $M(q)$, $C(q,\dot{q})\dot{q}$, $G(q)$, $F(\dot{q})$, payload inertia shifting, torque feasibility |
| `src/compensation.py` | `CompensationProfile` & `GravityCompensationFeedforward`: bounded inverse-dynamics + friction position-offset feedforward |
| `src/geometry.py` | Obstacle/capsule/report dataclasses and exact segment-segment, segment-point, and segment-AABB distance queries |
| `src/collision.py` | `CollisionChecker`: 6-link capsules, non-adjacent self-collision, table plane, obstacles, swept edges/trajectories, optional MuJoCo mesh check |
| `src/rrt_star.py` | `RRTStarPlanner`: 5D joint-space RRT\* with rewiring, multi-term cost, early-stop, deterministic seed, and shortcut smoothing |
| `src/robot_state.py` | `RawServoTelemetry`, `RobotState`, and calibrated servo degree/radian conversions |
| `src/state_estimator.py` | `StateEstimator`: 6-servo $\alpha$-$\beta$-$\gamma$ + velocity-blended state filter, stale/jump/abnormal detection, planning-gap re-seeding |
| `src/feedback_controller.py` | `SupervisoryFeedbackController`: outer-loop tracking monitor, velocity preview, anti-windup trim, and 5-mode fault classification |
| `src/motion_profiles.py` | Pure quintic time-scaling, figure-eight sampling, joint interpolation, and quintic-timed spline evaluation |
| `src/spline_timing.py` | $C^2$ natural cubic-spline time-scaling and multi-waypoint blending helpers |
| `src/trajectory.py` | `Trajectory` & `TrajectoryGenerator`: kinematic, torque, and collision-bounded joint/Cartesian trajectory generation |
| `src/figure_eight.py` | Continuous periodic-spline figure-eight trajectory generator with $C^2$ ramp-in/cruise/ramp-out |
| `src/safety.py` | `SafetyManager`: centralized 9-quantity pre-flight & runtime monitor with failure-mode `FaultAction` responses and `recover()` |
| `src/metrics.py` | `MetricsRecorder`: tracks all 14 Phase 11 performance metrics and exports structured JSON & CSV logs |
| `src/executor.py` | Real-time closed-loop trajectory execution engine with safety enforcement and disturbance replanning |
| `src/interactive_cli.py` | Mode D interactive text-command parser & dispatcher (direct XYZ execution, torque preserved) |
| `src/controller.py` | `RobotController`: central orchestrator implementing Modes A (direct joint), B (RRT\*), C (Cartesian IK + RRT\* fallback), and D |
| `hardware/bulk_read.py` | `BulkTelemetryReader`: single-packet `GroupSyncRead` over contiguous STS3215 bytes `56..63` |
| `hardware/bus_interface.py` | `FeetechBusBackend`: LeRobot STS3215 6-servo serial adapter (calibration bounds, goal priming, torque-hold preservation) |
| `hardware/motion.py` | Shared clamped quintic `Goal_Position` degree transfers for safe approach/return moves |
| `hardware/lerobot_demo.py` | Lightweight CLI entry point (`--dry-run`, readback, `--telemetry`, `--interactive`, `--move-joints`, `--move-cartesian`) |
| `hardware/validate_hardware.py` | Stepped conservative Stage 3 hardware validation suite |
| `hardware/figure_eight_hardware.py` | Lightweight CLI runner for `--dry-run`, `--sim`, and physical figure-eight execution |
| `simulation/mujoco_backend.py` | `MujocoBackend`: physics-stepping `RobotBackend` with fault/disturbance injection |
| `simulation/validate_system.py` | Stage 2 9-scenario full-system MuJoCo validation suite |
| `tools/visualize_scene.py` | 3D Matplotlib visualizer for link capsules, obstacles, collision regions, minimum clearance, and planned trajectories |
| `tools/plot_tracking.py` | 3-panel tracking/dynamics + 3D scene figure generator for figure-eight runs |
| `src/teach_program.py` | `TaughtPoint`, `TeachProgram`, JSON persistence (`config/programs/`), and floor-only config helper |
| `src/pick_place.py` | `PickPlaceRunner`: full-workspace top-down approach/retreat (`compute_above_pose`), vertical paths, floor-safe transit |
| `web/robot_service.py` | Thread-safe `RobotService` bridging `RobotController`/`PickPlaceRunner` to the Flask REST API |
| `web/app.py` | Flask `create_app()` factory and CLI entry point (`templates/index.html`, `static/style.css`, `static/app.js`) |
| `tests/` | Unit & integration tests (55 tests across all subsystems, including Teach & Follow and Flask API) |

## Mathematical Models & Uncalibrated Hardware Parameters

- **Manipulator Dynamics:** $M(q)\ddot{q} + C(q,\dot{q})\dot{q} + G(q) + F(\dot{q}) = \tau$, evaluated in SI units (`N·m`) using MuJoCo CRB/RNE (`mj_fullM`, `mj_rne`) with parallel-axis inertia shifting for payloads attached at `gripper_frame_link`, plus smooth Coulomb + viscous friction $F(\dot{q}) = f_c \tanh(\dot{q}/v_t) + b\dot{q}$.
- **Outer-Loop Supervisory Feedback:** The STS3215 retains its internal position PID (`P=32, I=0, D=32`, `Operating_Mode=0`). The supervisory loop monitors $e_{\text{joint}} = q_{\text{des}} - q_{\text{act}}$ and $e_{\text{cart}} = x_{\text{des}} - \text{FK}(q_{\text{act}})$, applying a deadband-gated, anti-windup-clamped outer PI trim and optional bounded compliance/friction feedforward (`Goal_Position` offsets only).
- **Explicitly Uncalibrated Parameters:**
  - Motor torque constant $K_t$ and gearbox efficiency are **not** calibrated per servo; `Present_Load` is a signed PWM duty proxy (`[-1, 1]`), NOT calibrated shaft torque.
  - `FrictionConfig` defaults (`coulomb_nm = 0.052`, `viscous_nms_rad = 0.60`) come from the nominal MJCF and are explicitly flagged `calibrated=False`. Empirically identified compliance/friction position-offset parameters for `miqi_bot` live in `config/miqi_bot.compensation.json`.

## Validation Results

### Stage 1: Unit & Integration Tests (`pytest tests -v`)
- **55/55 passed** covering FK vs. MuJoCo, Jacobian vs. finite differences, DLS IK, decomposed rigid-body dynamics & payload Jacobian-transpose check, capsule/obstacle/swept-trajectory collision detection, deterministic 5D RRT\* obstacle avoidance, 6-servo $\alpha$-$\beta$-$\gamma$ state estimation, 5-mode feedback classification & anti-windup, `SafetyManager` fault/recovery logic, kinematic/torque-bounded trajectory timing & $C^2$ spline waypoint blending, end-to-end `RobotController` Modes A–D, Teach & Follow pick-and-place across opposite sides of the workspace, and the Flask web API lifecycle.

### Stage 2: MuJoCo Full-System Simulation (`results/data/sim_validation_summary.json`)
- **9/9 scenarios passed:**
  - Multi-target Modes A & C RMS Cartesian error: `1.08–1.17 mm`
  - 5D RRT\* obstacle avoidance (`sim_rrt_obstacle_avoidance.png`): minimum clearance `17.72 mm`
  - Joint-limit boundaries: out-of-limits rejected; near-limit (`1.68 deg` margin) executed safely
  - Near-singular stretched configuration: $\sigma_{\min} = 0.0144$ vs. nominal $0.0833$
  - Payload variations: $0\text{ kg}$ ($0.5386\text{ N}\cdot\text{m}$), $0.15\text{ kg}$ ($1.042\text{ N}\cdot\text{m}$), $2.0\text{ kg}$ overload rejected
  - Gravity compensation (compliant sim): holding error reduced from `15.07 mm` to `2.60 mm`
  - Mechanical disturbances: brief disturbance recovered; sustained disturbance triggered `controlled_stop`
  - Motor torque saturation: classified as `MOTOR_SATURATION` with anti-windup freeze
  - Communication dropout: triggered `HOLD_POSITION` (torque preserved) and explicit `recover()` succeeded

### Stage 3: Physical Hardware Validation on `COM10` / `miqi_bot` (`results/data/hw_validation_summary.json`)
- **7/7 stepped hardware checks passed:**
  - Read-only 6-servo telemetry: `6.4 ms` latency, `7.6 V`, `31–33 °C`, `Present_Velocity` and `Present_Current` supported
  - Calibration bounds verified against `miqi_bot` calibration file
  - `2.0 s` position hold at `START_Q`: `4.49 mm` holding error, `0.41 deg` joint RMS error
  - Single-joint `+8 deg` move: `0.47 deg` joint RMS error
  - Gravity compensation calculation check: static holding torque `[-0.0, -0.370, -0.448, -0.116, -0.001] N·m` (`0.334` peak utilization)
  - Low-speed Cartesian moves (`+25 mm Z`, `+25 mm X`, return): `5.90–9.12 mm` RMS, returning to `1.30 mm` hold error
  - 5D RRT\* virtual-obstacle avoidance (`hw_rrt_validation.png`, `hw_rrt_trace.csv`): `planning_time = 8.35 s`, `exec_time = 14.48 s`, `joint_rms = 0.27 deg`, `cart_rms = 3.85 mm`, `min_clearance = 16.15 mm`, `est_peak_torque = 0.547 N·m`, `0` safety interventions, cleanly returned to rest and disabled torque.

## Known Limitations & Next Steps
- **No external metrology or vision:** Hardware Cartesian errors are computed from joint encoders through FK, so unmodeled link/gearbox compliance under heavy payloads is not directly observed by an external camera.
- **Sampled collision checking & static obstacles:** `CollisionChecker` validates edges by discrete sampling (`edge_step_rad`) against user-configured static obstacles; dynamic moving obstacles require live perception input.
- **Next steps:** Fit per-servo $K_t$ / current-to-torque calibration empirically, integrate an external camera (AprilTag / depth) into `StateEstimator` and `CollisionChecker`, and accelerate RRT\* edge queries via Cython/Numba or BVH culling for sub-second interactive replanning.

## Conventions

Metres and radians. Base frame {0}: x forward, y left, z up. End-effector frame = URDF `gripper_frame_link`. Joint order: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll. See `docs/Technical_report.md`.

IK accepts either a 3D position `(3,)` (orientation free) or a homogeneous pose `(4, 4)` (full 6D, solved in the least-squares sense since the arm has 5 DoF). The solver is damped least squares (`damping = 1e-2`, `orientation_weight = 0.2`) with joint-limit clamping and a `max_step` cap; convergence is checked against `position_tol = 1e-4` m and `orientation_tol = 1e-3` rad.
