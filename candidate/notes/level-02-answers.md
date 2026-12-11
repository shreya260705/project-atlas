# Level 2 Engineering Answers

1. **Black Box Design**:
   I chose a structured Markdown handover (`candidate/black-box/handover.md`) with a 2-minute quick-start checklist, verified robot limits, a complete audit table of all 7 shift records, an evidence index, workcell changes, a code map, and next actions. This format is immediately readable by both human engineers and fresh AI sessions without needing external tools or databases.

2. **Contradictions Caught**:
   First, `02_experiment_speed_cap.json` (`REC-02`) and `05_shift_beta_contradiction.md` claimed `0.80` was the safe maximum `speedScale`, which I disproved against `packages/robot-model/index.js` (`ROBOT_MODEL.timing.maxSpeedScale = 1.0`). Second, `05_shift_beta_contradiction.md` blamed IK inaccuracy for a Station A grasp failure, whereas `06_raw_fault_trace.json` (`REC-06`) proved IK was accurate (`dXY = 9.4 mm <= 32 mm` `graspRadiusXY`) and the real cause was `GRIPPER_SLIP_FAULT`.

3. **Optimization Hypothesis & Result**:
   I targeted conservative `speedScale` (`0.35–0.75`), excessive `hoverOffset` (`0.14 m`), first-match via-point selection, and redundant retract moves during slip recovery. By using `speedScale = 1.0` for transit (`0.9` for linear moves), `hoverOffset = 0.09 m`, minimum-joint-distance via-point selection, and in-place slip retry, aggregate `simTime` improved by **+31.35%** (`8.533 s -> 5.8575 s`), `totalJointMovement` by **+14.34%** (`10.8593 -> 9.3021 rad`), and `endEffectorPathLength` by **+12.05%** (`2.1372 -> 1.8796 m`), with `12/12` passes and `0` collisions.

4. **Trade-Offs & Continuity**:
   Reducing `hoverOffset` to `0.09 m` and increasing `speedScale` to `0.9–1.0` leaves smaller vertical hover margins, though all swept collision checks (`safetyMargin = 0.005 m`) and `GRIPPER_SLIP_FAULT` recovery remain enforced; `avgCmds` also increased slightly (`9.5 -> 9.67`) to achieve shorter joint-space paths. A fresh reader using `candidate/black-box/handover.md` can immediately see the true `1.0` speed limit, `0.42 m` barrier / `efficiency_corridor` geometry, and slip recovery behavior without repeating debunked shift assumptions.
