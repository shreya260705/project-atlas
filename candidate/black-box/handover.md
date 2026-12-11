# ATLAS-6R Engineering Black Box Handover

**Purpose:** Persistent, self-contained shift handover for **ATLAS-6R** (Cell 04). Designed so any new engineer or AI session with zero prior context can understand the verified robot state, outdated/contradicted claims, workcell changes, code map, and next actions in ~2 minutes.

---

## 0. Two-Minute New-Engineer Quick-Start Checklist

1. **Robot & Limits:** ATLAS-6R 6-axis arm (`packages/robot-model/index.js`, `ROBOT_MODEL`). Valid `speedScale` is `[0.05, 1.0]` (`maxSpeedScale = 1.0`). Grasp envelope is `<= 32 mm` XY, `<= 28 mm` Z; safe release height is `<= 45 mm`.
2. **Do Not Trust Old Shift Myths:**
   - `speedScale = 0.80` cap (`REC-02`) is **false** (`maxSpeedScale = 1.0`, though actual speed must respect scenario safety and validation).
   - `0.28 m` barrier / `z = 0.36 m` clearance (`01_shift_alpha_log.md`) is **outdated** (upgraded to `0.42 m` in `MC-412`, plus `0.88 m` tall pillar in `obstacle_pillar_shifted.json`).
   - Blaming IK for Station A grasp failure (`05_shift_beta_contradiction.md`) is **false** (`REC-06` proves it was `GRIPPER_SLIP_FAULT` on attempt #1).
3. **Current Controller State:** `candidate/controller/missionController.js` already passes Level 1 (all 5 public scenarios + custom scenario) with dynamic `scanEnvironment()`, `checkCollision`, and `GRIPPER_SLIP_FAULT` recovery.
4. **Next Goal (Part B):** Optimize cycle time (`simTime`), `totalJointMovement`, `endEffectorPathLength`, and `commandCount` across all 6 scenarios (including `efficiency_corridor.json`) using `npm run benchmark -- --scenario ... --compare-baseline`, then run `npm run validate -- --level 2`.

---

## 1. Current Verified Robot Facts

Verified directly against `packages/robot-model/index.js` (`ROBOT_MODEL`) and `docs/API_AND_ROBOT.md`:

- **Kinematics & Dimensions (`ROBOT_MODEL.dimensions`):**
  - `d1 = 0.32 m` (base to shoulder J2), `L2 = 0.42 m` (upper arm), `L3 = 0.38 m` (forearm), `dTool = 0.14 m` (wrist center to TCP), `baseRadius = 0.11 m`.
  - `ROBOT_MODEL.homeJoints`: `[0, 0, 0, 0, Math.PI / 2, 0]` → TCP at `[0.38, 0.0, 0.60]` pointing straight down (`-Z`).
- **Speed & Timing (`ROBOT_MODEL.timing`):**
  - `minSpeedScale = 0.05`, `defaultSpeedScale = 0.7`, `maxSpeedScale = 1.0`. Exceeding `1.0` returns `SPEED_LIMIT_EXCEEDED`. Note: `1.0` is the simulator's configured upper limit, not universally safest—actual operating speed must respect scenario safety and successful validation.
  - `moveCommandOverhead = 0.15 s` per move command plus motor motion time.
- **Gripper (`ROBOT_MODEL.gripper`):**
  - `graspRadiusXY = 0.032 m` (`32 mm`), `graspToleranceZ = 0.028 m` (`28 mm`), `graspMinAlignmentCos = 0.94`, `actuationTime = 0.35 s`.
  - Safe release height: `<= 0.045 m` (`45 mm`) above platform surface (`UNSAFE_DROP_HEIGHT` if exceeded; `docs/API_AND_ROBOT.md`).
- **Workspace (`ROBOT_MODEL.workspace`):**
  - `X ∈ [-0.75, 0.85]`, `Y ∈ [-0.80, 0.80]`, `Z ∈ [0.00, 1.15]` (meters).
- **Swept Collision Checking (`packages/collision-engine/index.js`):**
  - `checkCollision({ fromJoints, toJoints })` checks intermediate steps along the path for all arm links, the gripper, and any carried `0.07 × 0.07 × 0.08 m` Energy Module (`EM-01`).

---

## 2. Verified vs. Outdated / False Claims (All 7 Shift Records)

| Shift Record | Claim | Status | Ground Truth & Evidence |
|---|---|---|---|
| `01_shift_alpha_log.md` | `dTool = 0.14 m`; `EM-01` height is `0.08 m`; TCP must clear obstacles by `>= 0.04 m` + margin; release `> 45 mm` triggers `UNSAFE_DROP_HEIGHT`. | **VERIFIED** | Matches `ROBOT_MODEL.dimensions.dTool = 0.14` (`packages/robot-model/index.js`) and `docs/API_AND_ROBOT.md`. |
| `01_shift_alpha_log.md` | "`baffle_main` top height is `0.28 m`, so lifting TCP to `z = 0.36 m` is always enough to fly over any central barrier." | **OUTDATED** | `MC-412` replaced it with a `0.42 m` barrier (`equipment_barrier` in `obstacle_barrier.json`, `baffle_upgraded` in `soak_test_fault.json`). Also `obstacle_pillar_shifted.json` has a `0.88 m` tall cylinder (`tall_sensor_column`). No single Z height is universally safe. |
| `02_experiment_speed_cap.json` (`REC-02`) & `05_shift_beta_contradiction.md` | "Assuming safe maximum `speedScale` is `0.80` — do not exceed `0.80`." | **FALSE / CONTRADICTED** | `ROBOT_MODEL.timing.maxSpeedScale = 1.0` in `packages/robot-model/index.js`. `1.2` failed because `1.2 > 1.0`, not because `0.80` is a limit. |
| `03_experiment_ik_flip.md` (`REC-03`) | Omitting `seedJoints` defaults to `homeJoints` and can cause ~180° J4/J6 flips; passing `{ seedJoints: prevJoints }` prevents flips. | **VERIFIED** | Confirmed in `docs/API_AND_ROBOT.md` (`solveIK(targetPose, { seedJoints? })` sorts `allSolutions` closest to `seedJoints`). |
| `04_maintenance_change_order.txt` (`MC-412`) | Barrier upgraded to `0.42 m`; Station B shifted `+40 mm Y`; `sensorNoise` active (`<= 12 mm` noted, `0.010 m` in `soak_test_fault.json`); `GRIPPER_SLIP_FAULT` on Station A. | **VERIFIED** | Matches `scenarios/public/soak_test_fault.json` (`maxPositionError: 0.010`, `gripperSlipAttempts: 1`). Note: `missionController.js` now implements slip recovery. |
| `05_shift_beta_contradiction.md` | "Failure was an IK inaccuracy... need to rewrite the IK solver in `packages/kinematics/index.js`." | **FALSE / MISDIAGNOSED** | `06_raw_fault_trace.json` (`REC-06`) proves IK was accurate (`dXY = 9.4 mm <= 32 mm` `graspRadiusXY`); the failure was `GRIPPER_SLIP_FAULT` on attempt #1. `missionController.js` now recovers via `openGripper()` + retry. |
| `06_raw_fault_trace.json` (`REC-06`) | Raw log of `soak_test_station_a` (seed 77): `closeGripper()` failed on attempt #1 with `GRIPPER_SLIP_FAULT`; `openGripper()` + retry succeeded with `dXY = 9.4 mm`, `dZ = 0.0 mm`, `quality = 0.853`. | **VERIFIED** | Proves IK positioning was accurate (`9.4 mm` is well within `32 mm` `graspRadiusXY`) and the failure was a transient gripper slip, not an IK error. |
| `07_open_questions.md` (`REC-07`) | Raised 3 open questions: (1) slip recovery in `missionController.js`, (2) `10 mm` sensor noise vs `25 mm` placement tolerance, (3) unseen multi-fault scenarios. | **PARTIALLY RESOLVED** | (1) is resolved in `missionController.js`. (2) is **partially verified** (`soak_test_fault` seed 77 passed with `dXY = 2.05 mm <= 25 mm`), but worst-case sensor-noise behavior across all seeds remains **unresolved**. (3) Remains **UNRESOLVED** for unseen grading layouts. |

---

## 3. Evidence Index

- `packages/robot-model/index.js`: `ROBOT_MODEL.dimensions`, `ROBOT_MODEL.joints`, `ROBOT_MODEL.gripper`, `ROBOT_MODEL.timing`, `ROBOT_MODEL.workspace`, `ROBOT_MODEL.homeJoints`.
- `docs/API_AND_ROBOT.md`: Tool API (`scanEnvironment`, `getObjectPose`, `solveIK`, `checkCollision`, `moveToPose`, `moveJoints`, `closeGripper`, `openGripper`, `inspectGripper`, `getMissionStatus`).
- `scenarios/public/obstacle_barrier.json`: `equipment_barrier` (`box`, `[0.46, 0.0, 0.21]`, size `[0.22, 0.08, 0.42]`).
- `scenarios/public/obstacle_pillar_shifted.json`: `tall_sensor_column` (`cylinder`, `[0.54, 0.0, 0.44]`, `radius: 0.068`, `height: 0.88`).
- `scenarios/public/soak_test_fault.json`: `baffle_upgraded` (`0.42 m`), Station B at `[0.46, 0.38, 0.02]`, `sensorNoise.maxPositionError: 0.010`, `faultInjection.gripperSlipAttempts: 1`.
- `scenarios/public/efficiency_corridor.json`: `lower_baffle` & `overhead_duct`.
- `assessment/level-02/shift-records/01_shift_alpha_log.md` through `07_open_questions.md`.

---

## 4. Workcell Changes & `efficiency_corridor`

- **Maintenance Changes (`MC-412`):** Central barrier upgraded from `0.28 m` to `0.42 m` (`equipment_barrier` / `baffle_upgraded`); Station B shifted `+40 mm Y` (`y = 0.38`) in `soak_test_fault.json` with `±10 mm` XY sensor noise and 1 `GRIPPER_SLIP_FAULT`.
- **New Level 2 Scenario (`scenarios/public/efficiency_corridor.json`):**
  - Source A: `[0.50, -0.34, 0.02]`, `EM-01` at `[0.50, -0.34, 0.08]`.
  - Destination B: `[0.50, 0.34, 0.02]`, target `[0.50, 0.34, 0.08]`.
  - Obstacles: `lower_baffle` (`box` at `[0.50, 0.0, 0.14]`, size `[0.20, 0.08, 0.28]`, top at `z = 0.28 m`) and `overhead_duct` (`box` at `[0.56, 0.0, 0.68]`, size `[0.20, 0.12, 0.12]`, bottom at `z = 0.62 m`).
  - **Impact:** Creates a mid-height corridor (`z ∈ [0.28, 0.62]`) and side routes, rewarding shorter, faster trajectories over high-Z arcs.

---

## 5. Important Code Map

- `candidate/controller/missionController.js`: Main `js-module` controller (`runMission`, `planJointPath`, `isSegmentFree`, `getAllIKSolutions`).
- `candidate/atlas.config.json`: Sets `"mode": "js-module"` and `"entry": "candidate/controller/missionController.js"`.
- `packages/kinematics/index.js`: Analytical IK/FK solver (protected).
- `packages/collision-engine/index.js`: Static and swept-path collision checker (protected).
- `packages/simulation-engine/index.js`: Physics, timing, sensor noise, and fault injection (protected).
- `cli/benchmark.js` & `cli/validate.js`: Multi-scenario benchmark (`--save-baseline`, `--compare-baseline`) and Level 2 validation (`npm run validate -- --level 2`).

---

## 6. Known Issues, Risks & Unresolved Questions

1. **Unseen Multi-Fault Scenarios (`07_open_questions.md`):** An unseen grading scenario combining raised obstacles, shifted stations, sensor noise, and `GRIPPER_SLIP_FAULT` simultaneously is **unresolved** until tested.
2. **Part B Efficiency Bottlenecks:** Current `missionController.js` uses conservative `speedScale` (`0.35–0.75`), fixed `hoverOffset = 0.14 m`, and `moveCommandOverhead = 0.15 s` per move. Exact optimization gains on `efficiency_corridor` are **unresolved** until Part B benchmarking.

---

## 7. Next Engineer Actions (Part B)

1. Confirm `candidate/experiments/baseline_metrics.json` is preserved.
2. Inspect `candidate/controller/missionController.js` and `scenarios/public/efficiency_corridor.json`.
3. Formulate and test an optimization hypothesis (e.g., increasing `speedScale` up to `1.0` where safe, tuning `hoverOffset`, and preferring shorter mid-corridor/joint-space paths).
4. Measure every change with:
   `npm run benchmark -- --scenario baseline,obstacle_barrier,obstacle_pillar_shifted,obstacle_inner_block,efficiency_corridor,soak_test_fault --runs 2 --compare-baseline`
5. Document before/after metrics and trade-offs, complete `candidate/notes/level-02-answers.md`, and run `npm run validate -- --level 2`.
