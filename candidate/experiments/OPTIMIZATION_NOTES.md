# Level 2 Optimization Notes

## 1. Original Baseline Metrics (`candidate/experiments/baseline_metrics.json`)
- **Aggregate (12/12 runs, 0 collisions, 0 violations):**
  - `avgSimTime`: `8.533 s`
  - `avgJointMovement`: `10.8593 rad`
  - `avgPathLength`: `2.1372 m`
  - `avgCommandCount`: `9.5`

## 2. Optimization Hypotheses & Controller Changes (`candidate/controller/missionController.js`)
1. **Speed Scale (`speedScale = 1.0` for transit, `0.9` for linear pick/place):**
   - *Hypothesis:* `ROBOT_MODEL.timing.maxSpeedScale` is `1.0` (not `0.80` as claimed in `REC-02`), so increasing transit `speedScale` from `0.70–0.75` to `1.0` and linear moves from `0.35–0.50` to `0.90` will significantly reduce `simTime` without violating limits or collision checks.
2. **Minimum-Joint-Distance Via-Point Selection (`planJointPath`):**
   - *Hypothesis:* Instead of taking the *first* collision-free via-point, evaluating all 1-via-point candidates and selecting the one minimizing `jointDistance(startJoints, qVia) + jointDistance(qVia, qGoal)` will find shorter, smoother paths (especially through the `z ∈ [0.28, 0.62]` mid-corridor in `efficiency_corridor.json`).
3. **Reduced Hover Offset (`0.14 m -> 0.09 m`):**
   - *Hypothesis:* Lowering `hoverOffset` to `0.09 m` (`hoverZ >= 0.17 m`) shortens vertical linear descents/ascents while maintaining safe clearance above `EM-01` (`0.08 m` tall).
4. **In-Place Slip Recovery (`soak_test_fault`):**
   - *Hypothesis:* On `GRIPPER_SLIP_FAULT`, calling `openGripper()` and re-reading `getObjectPose(targetId)` without unnecessarily retracting to hover height (when `dXY <= 0.015 m`) saves 2 move commands (`0.30 s` overhead + motion time).

## 3. Before vs. After Benchmark Comparison (`--runs 2 --compare-baseline`)

| Scenario | Baseline Time | Final Time | Baseline Joint | Final Joint | Baseline Path | Final Path | Baseline Cmds | Final Cmds | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline` | 7.4037s | **4.8977s** | 7.6924 | **6.9000** | 1.8927m | **1.6716m** | 8 | 8 | 2/2 |
| `obstacle_barrier` | 7.9537s | **5.4298s** | 10.1055 | **8.8610** | 2.1159m | **1.8168m** | 9 | 9 | 2/2 |
| `obstacle_pillar_shifted` | 8.5662s | **6.1827s** | 12.6346 | **11.4327** | 2.2116m | **1.8353m** | 9 | 10 | 2/2 |
| `obstacle_inner_block` | 7.9989s | **6.5282s** | 9.6651 | 10.6469 | 2.1158m | 2.2633m | 9 | 10 | 2/2 |
| `efficiency_corridor` | 8.5495s | **5.9442s** | 13.1914 | **8.2686** | 2.0282m | **1.7899m** | 9 | 10 | 2/2 |
| `soak_test_fault` | 10.7261s | **6.1625s** | 11.8668 | **9.7033** | 2.4588m | **1.9008m** | 13 | **11** | 2/2 |
| **Aggregate** | **8.5330s** | **5.8575s** | **10.8593** | **9.3021** | **2.1372m** | **1.8796m** | **9.5** | **9.67** | **12/12** |

- **Overall Improvement:** `simTime` **+31.35%**, `totalJointMovement` **+14.34%**, `endEffectorPathLength` **+12.05%**, `commandCount` **-1.79%**.
- **Reliability:** `12/12` (100% pass), `0` collisions, `0` joint/workspace violations.

## 4. Trade-Offs
- `avgCmds` increased slightly (`9.5 -> 9.67`) because the minimum-joint-distance planner selected 2-segment via-paths on `obstacle_pillar_shifted` and `efficiency_corridor` where it had previously used 1-segment or different detours, trading 1 extra `0.15 s` command overhead for a large reduction in joint travel (`13.19 -> 8.27 rad` on `efficiency_corridor`) and total `simTime`.
- All swept collision checks (`safetyMargin = 0.005 m`) and `GRIPPER_SLIP_FAULT` recovery remain fully intact.
