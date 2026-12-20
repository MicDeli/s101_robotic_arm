# LeRobot SO-101 – Kinematics, IK, Supervisory Control & Teach-and-Repeat

**Team members:** Palaniappan, Apurva · Adrah, Michael · Karmacharya, Harjit  
Course project for *Introduction to Robotic Manipulation*: Product-of-Exponentials (PoE) kinematics, geometric Jacobian, damped least-squares (DLS) inverse kinematics, physics-aware supervisory Cartesian control, 5D RRT\* planning, continuous figure-eight tracking, and a 3D WebGL Teach-and-Repeat pick-and-place studio for the 5-DoF LeRobot SO-101 arm.

The full 6-page LaTeX technical report is available in [`docs/report_latex/report.pdf`](docs/report_latex/report.pdf) (source: [`docs/report_latex/report.tex`](docs/report_latex/report.tex)).

---

## Repository Layout

All core robotics math, planning, dynamics, estimation, feedback, trajectory timing, and safety live in `src/` with **zero hardware/serial/web imports**. Hardware (`hardware/bus_interface.py`) and MuJoCo (`simulation/mujoco_backend.py`) implement the `RobotBackend` protocol injected into `RobotController`.

| Path | Responsibility |
|---|---|
| `src/so101_model.py` | PoE screw axes, home pose `M`, `START_Q`, joint names, and URDF joint limits |
| `src/forward_kinematics.py` | Closed-form Rodrigues PoE FK, joint frames, and vectorized position queries |
| `src/jacobian.py` | $6\times 5$ geometric point Jacobian, $\sigma_{\min}$, and Yoshikawa manipulability |
| `src/inverse_kinematics.py` | Damped least-squares (DLS) IK for 3D position or 6D pose with active `joint_limits` |
| `src/robot_control.py` | Continuous IK waypoint planner with joint-step and limit validation |
| `src/sts3215.py` | Voltage-interpolated Feetech STS3215-C001 datasheet speed–torque envelope (`6.0–7.4 V`) |
| `src/dynamics.py` | Decomposed $M(q)\ddot{q}+C(q,\dot{q})\dot{q}+G(q)+F(\dot{q})=\tau$ via MuJoCo CRB/RNE + payload |
| `src/compensation.py` | Bounded compliance/friction `Goal_Position` feedforward profile loader |
| `src/geometry.py`, `src/collision.py` | 6-link capsule geometry, self-collision, table plane, obstacles, and swept edge checks |
| `src/rrt_star.py` | 5D joint-space RRT\* with rewiring, multi-term cost, deterministic seed, and smoothing |
| `src/robot_state.py`, `src/state_estimator.py` | Calibrated servo conversions and 6-servo $\alpha$-$\beta$-$\gamma$ telemetry estimator |
| `src/feedback_controller.py` | Outer-loop supervisory monitor, anti-windup trim, and 5-mode fault classification |
| `src/motion_profiles.py`, `src/spline_timing.py` | Quintic time-scaling, figure-eight sampling, and $C^2$ natural cubic-spline blending |
| `src/trajectory.py` | Kinematic, collision, and torque-bounded trajectory generator |
| `src/figure_eight.py` | $180\times 108\text{ mm}$ tilted figure-eight with periodic IK closure and $C^2$ spline |
| `src/safety.py`, `src/metrics.py` | Centralized safety manager (fault/recovery) and structured JSON/CSV metrics logger |
| `src/executor.py`, `src/interactive_cli.py`, `src/controller.py` | Real-time execution loop, Mode D CLI parser, and central `RobotController` |
| `src/teach_program.py`, `src/pick_place.py` | Teach & Repeat data model, JSON persistence, vertical pitch-locked IK, and floor-safe planner |
| `hardware/bulk_read.py`, `hardware/bus_interface.py`, `hardware/motion.py` | Single-packet `GroupSyncRead`, LeRobot STS3215 adapter (overload-safe `sync_write` gripper), and quintic transfers |
| `hardware/lerobot_demo.py`, `hardware/figure_eight_hardware.py`, `hardware/validate_hardware.py` | CLI entry points for dry-run, telemetry, interactive XYZ control, figure-eight, and Stage 3 validation |
| `simulation/mujoco_backend.py`, `simulation/validate_*.py` | MuJoCo physics backend and FK / Jacobian / IK / full-system validation scripts |
| `web/app.py`, `web/robot_service.py`, `web/robot_mesh.py` | Flask REST API, thread-safe robot controller bridge, and STL mesh/dome generator |
| `web/templates/index.html`, `web/static/{app.js,style.css,viewer3d.js}` | Single-page Teach & Repeat studio with live WebGL2 CAD arm viewer |
| `tools/derive_poe_from_urdf.py`, `tools/plot_tracking.py`, `tools/visualize_scene.py` | URDF-to-PoE extractor, tracking plot generator, and 3D collision-scene visualizer |
| `config/miqi_bot.compensation.json`, `config/programs/` | Empirical feedforward calibration for `miqi_bot` and saved Teach & Repeat JSON programs |
| `models/so101/`, `results/`, `docs/report_latex/` | Official SO-101 URDF/MJCF/STL meshes, validated CSV/JSON/PNG outputs, and LaTeX report |
| `tests/` | 5 pytest suites (43 tests): FK, IK/Jacobian, trajectory/controller, Teach & Follow, Flask API |

---

## Setup & Installation

### 1. Core Python Environment (Simulation, Tests & Web UI)

```bash
conda create -n lerobot_ik python=3.12 -y
conda activate lerobot_ik
pip install -r requirements.txt
```

`requirements.txt` installs `numpy`, `scipy`, `matplotlib`, `mujoco`, `pytest`, and `flask`.

### 2. Physical Hardware Dependencies (Optional)

To run on a physical SO-101 arm with Feetech STS3215 servos, additionally install `lerobot >= 0.6.2` and `feetech-servo-sdk` (or activate your existing `lerobot` conda environment). Ensure the LeRobot motor calibration file matches your robot ID (e.g., `miqi_bot` on port `COM10` stored at `~/.cache/huggingface/lerobot/calibration/robots/so_follower/miqi_bot.json`).

### 3. Working Directory & `PYTHONPATH`

Run all commands from inside `s101_robotic_arm/` with `PYTHONPATH` set to `.`:

- **Windows PowerShell:**
  ```powershell
  cd s101_robotic_arm
  $env:PYTHONPATH = "."
  ```
- **Linux / macOS:**
  ```bash
  cd s101_robotic_arm
  export PYTHONPATH="."
  ```

---

## Run Instructions

### Unit & Integration Tests (43 tests)
```bash
pytest tests -v
```

### Simulation & Kinematics Validation
```bash
python simulation/validate_fk_mujoco.py        # PoE FK vs MuJoCo (9 named + 1,000 random configs)
python simulation/validate_jacobian_fd.py      # Analytic Jacobian vs central finite differences
python simulation/validate_ik_mujoco.py        # DLS IK vs MuJoCo (targets A-E + unreachable U)
python simulation/validate_system.py           # Stage 2 full-system MuJoCo validation (9 scenarios)
python tools/visualize_scene.py                # 3D Matplotlib collision & clearance visualizer
```

### Figure-Eight Demo (Offline, Sim, or Hardware)
```bash
python -m hardware.figure_eight_hardware --dry-run                       # offline kinematics/safety check
python -m hardware.figure_eight_hardware --sim                           # MuJoCo simulation + plots
python -m hardware.figure_eight_hardware --port COM10 --id miqi_bot      # physical arm (180x108 mm, 125 Hz)
```

### Hardware CLI & Stepped Validation
```bash
python -m hardware.lerobot_demo --dry-run                                # offline model-limit check
python -m hardware.lerobot_demo --port COM10 --id miqi_bot --telemetry   # read-only 6-servo snapshot
python -m hardware.lerobot_demo --port COM10 --id miqi_bot --interactive # interactive XYZ/joint CLI
python -m hardware.validate_hardware --port COM10 --id miqi_bot          # Stage 3 stepped hardware tests
```

### Teach & Repeat Flask Web UI
```bash
python -m web.app --host 127.0.0.1 --port 5000
```
Then open **http://127.0.0.1:5000** in your browser.

### Compile the LaTeX Technical Report
```bash
cd docs/report_latex
pdflatex report.tex && pdflatex report.tex
```

---

## How Teach & Repeat Works

The Teach & Repeat system (`src/teach_program.py`, `src/pick_place.py`) lets you physically guide the arm (or jog it in MuJoCo simulation) to record `pick`, `drop`, `waypoint`, and `base` poses in an **obstacle-free workspace above a configurable floor plane** (`floor_z_m`). Programs are saved as JSON files under `config/programs/`.

Each recorded `TaughtPoint` stores:
- Joint configuration `q_rad` (5 arm joints) and Cartesian TCP `xyz_m`
- Point type (`pick`, `drop`, `waypoint`, or `base`)
- Gripper parameters: `gripper_pct` (target jaw close width; **automatically captured from live servo position in Teach Mode**), `grip_strength_pct` (STS3215 torque limit `[10, 100]%`), `open_pct` (jaw release/pre-approach width), `clearance_m` (vertical top-down offset), and `dwell_s` (pause after grasp/release).

### Motion Planning Pipeline (Pick → Drop)

1. **Top-Down Clearance Pose (`compute_above_pose`):**  
   For every `pick` and `drop` point, the planner computes an elevated pose `clearance_m` directly above the recorded TCP by marching upward in `~10 mm` increments with **active-set nullspace projection** (`vertical_pitch_ik`) so gripper pitch and roll stay locked. If a limit or singularity blocks the straight march, it automatically falls back through 6D pose IK → 3D position IK → radial-inward dome IK → joint-space lift.
2. **Floor-Safe Transit (`plan_floor_safe_transit`):**  
   To move between points (e.g., *above Pick* → *above Drop* or to a `waypoint`/`base`), it uses the fastest safe path:
   - **Direct joint-space line** if `collision.is_edge_valid()` passes (most common and fastest).
   - **2-segment lifted arch** (raises `shoulder_lift` and bends `elbow_flex`) if the straight line clips the floor margin.
   - **5D RRT\* global planner** (`RRTStarPlanner`) with shortcut smoothing if both fail.
3. **Straight Vertical Descent & Lift (`build_vertical_path`):**  
   Before picking/dropping, the arm executes a 6-knot vertical Cartesian descent with pitch/roll locked to the recorded grasp pose (`lock_pitch_to="end"`), actuates the gripper, waits `dwell_s`, then lifts straight upward (`lock_pitch_to="start"`). A **0.003 rad spline headroom** and **Z-monotone guard** disable cubic-spline blending if any sample dips more than `0.5 mm` below the segment minimum Z, preventing the gripper from pressing into the table or knocking object edges.
4. **Time-Parameterization & Safety (`_run_path`):**  
   All paths are converted to $C^2$ cubic splines respecting joint position (URDF $\cap$ calibrated hardware limits), velocity, acceleration, jerk, floor clearance, and torque limits, then verified by `SafetyManager` before execution.
5. **Overload-Safe Gripper Control (`hardware/bus_interface.py`):**  
   Gripper commands use broadcast `sync_write` (never unicast `write`) and pulse `Torque_Enable=0` for `15 ms` on servo 6 alone when opening, clearing any latched STS3215 Overload status bit accumulated while holding a rigid object.

---

## How to Use the Teach & Repeat Web UI

### 1. Connect
- In the top control bar, choose **MuJoCo Sim** (for offline testing) or **Physical Hardware**.
- For physical hardware, enter your serial port (default `COM10`) and calibration ID (default `miqi_bot`), then click **Connect**.

### 2. Move the Arm (Two Ways)
- **Teach Mode (Free-Drive on Hardware):** Click **Teach Mode: OFF** to toggle **TEACH FREE-DRIVE** (disables torque on all 6 servos). Manually guide the arm and position the gripper jaws around your object. In Teach Mode, `Grip Target (%)` automatically tracks the live measured jaw opening so it is recorded with your point.
- **Direct Control Panel:**
  - **Joint Sliders:** Drag any of the 5 arm joints and click **Move to Sliders** (**Sync Current** snaps sliders to the live pose).
  - **Gripper Test:** Slide or click **Open** / **Grip** / **Set Gripper** to test jaw opening and holding strength.
  - **Go XYZ:** Enter target `X`, `Y`, `Z` in mm and click **Go XYZ**.
  - **Cartesian Jog (`+X/-X/+Y/-Y/+Z/-Z`):** **Tap** once (`< 220 ms`) for a `15 mm` step, or **press and hold** for continuous jogging until release (protected by a `1.5 s` watchdog).

### 3. Record Points
Configure the fields under **Teach & Record Point**:
- **Label:** Optional name (auto-fills `Pick 1`, `Drop 1`, etc. if left blank).
- **Grip Target (%):** Target jaw position when grasping (`0%` closed, `100%` open; auto-tracks live jaw in Teach Mode).
- **Grip Strength (%):** Torque limit applied while holding (`10–100%`; e.g., `60%`).
- **Open Width (%):** Jaw opening before picking and when releasing (default `85%`).
- **Top Clearance (mm):** Vertical approach/retreat height above the target (`15–250 mm`; default `70 mm`).
- **Dwell (s):** Pause after closing/opening the gripper before lifting (`0–5 s`; default `0.4 s`).

Then click:
- **Record PICK** — records a top-down pick point.
- **Record DROP** — records a top-down drop/release point (replays the exact recorded drop posture).
- **Waypoint** — records a pass-through posture (no gripper action, no vertical lift/descent) to guide the arm cleanly between areas.
- **Set Base Here** — saves the current collision-free pose as the safe home/return pose.

### 4. Validate, Save & Run a Sequence
Under **Sequence & Follow**:
- Adjust **Program Name**, **Speed Scale** (`0.15–1.4`), **Floor Z (mm)**, **Loops**, and **Return to Base**, then click **Apply**.
- Use **Save** / **Load** to persist or reload JSON programs from `config/programs/`.
- Use the per-point buttons in the list to **GoTo** a single point, reorder points, or delete them.
- Click **Validate** to verify every point's upward clearance pose, floor margin, and torque feasibility offline before moving.
- Click **Go Base** to return to the saved base pose, or **Run Sequence** to execute all loops automatically. Watch the **Activity Console** (`events.log`) for live status.

### 5. 3D WebGL Viewer & Safety Controls
- **Camera presets:** `3D Iso`, `Side`, `Top`, `Front`, and `Gripper Zoom`; drag to orbit, right/Shift-drag to pan, scroll to zoom.
- **Overlays:** toggle `3D Dome` (reachable workspace envelope), `Link Labels`, and `TCP Axes`. The viewer renders all 7 SO-101 CAD STL bodies including the live moving gripper jaw.
- **Safety buttons:** **STOP** cancels the current trajectory smoothly (holding torque); **E-STOP** immediately halts execution and disables torque on hardware; **Recover** clears a safety lockout after inspecting the arm.

---

## Validation Summary

| Stage | Suite | Result |
|---|---|---|
| Stage 1: Unit & integration | `pytest tests -v` | **43/43 passed** |
| Stage 1: FK vs MuJoCo | `validate_fk_mujoco.py` (1,000 random) | Max pos error `1.48e-8 m`, max rot error `6.66e-8 rad` |
| Stage 1: Jacobian vs FD | `validate_jacobian_fd.py` (500 random) | Max abs diff `2.44e-10` |
| Stage 1: DLS IK vs MuJoCo | `validate_ik_mujoco.py` (A–E + U) | A–E converged in `2–4` iters (`≤ 9.98e-5 m`); U cleanly rejected |
| Stage 2: Full-system MuJoCo | `validate_system.py` | **9/9 scenarios passed** (RRT\* clearance `17.72 mm`, gravity comp `15.07 → 2.47 mm`) |
| Stage 3: Physical hardware | `validate_hardware.py` (`COM10` / `miqi_bot`) | **7/7 passed** (hold `4.49 mm`, RRT\* `3.85 mm` cart RMS / `16.15 mm` clearance) |
| Continuous Figure-8 (`180×108 mm`) | `figure_eight_hardware.py` | Sim: `5.81 mm` RMS · HW: `5.70 mm` RMS (`0` safety interventions) |

---

## Coordinate Conventions

- Units: metres and radians internally (UI and CLI accept mm and degrees).
- Base frame `{0}`: origin at `base_link` on the table plane, `+x` forward, `+y` left, `+z` up.
- End-effector frame `{e}`: URDF `gripper_frame_link` centered between the jaws (`7.9 mm` off the wrist-roll axis).
- Joint order: `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll` (plus `gripper` servo ID 6).
