# Level 1 Engineering Answers

1. **Language & Routing Approach**:
   I chose JavaScript (`js-module` mode in `candidate/atlas.config.json`) inside `candidate/controller/missionController.js`. The controller dynamically reads `env.objects`, `env.destination`, and `env.obstacles` via `scanEnvironment()`, then plans collision-free joint-space paths using `solveIK` (iterating over all returned `allSolutions` branches) and `checkCollision({ fromJoints, toJoints }, { safetyMargin: 0.005 })`. When a direct segment collides, it searches candidate 3D via-points across multiple heights, inner/outer X radii, and lateral Y offsets (with a 2-via-point fallback) to route around barriers, tall pillars, and inner equipment racks.

2. **Physical Limits & Swept Collisions**:
   Swept collision checking (`checkCollision` across arm links, gripper, and the carried `0.07 × 0.07 × 0.08 m` box) and IK branch selection mattered most. In `obstacle_pillar_shifted` and `obstacle_inner_block`, a single high-Z or inner-X detour fails, so testing multiple IK branches and multi-directional via-points before executing `moveJoints` was essential to guarantee zero collisions.

3. **Fault & Uncertainty Recovery**:
   In `soak_test_fault`, I handle `GRIPPER_SLIP_FAULT` by checking both `closeGripper().ok` and `inspectGripper().data.holdingObjectId === targetId` inside a bounded 4-attempt retry loop. On a slip, the controller calls `openGripper()`, retracts linearly to hover height, re-reads `getObjectPose(targetId)`, and re-descends cleanly. Because `±10 mm` XY sensor uncertainty is within the `32 mm` grasp envelope, avoiding extra XY bias allows reliable capture.

4. **Custom Scenario & Verification**:
   I added `candidate/experiments/custom_dual_obstacles.json`, which combines an inner corridor box (`x = 0.28`) and an outer tall cylinder (`x = 0.56, h = 0.80 m`) with shifted stations, and verified it passes with `npm run sim`. An obstacle layout that forms a complete wall across all reachable X and Z clearances (leaving no collision-free 2-via-point corridor) could still break this planner. I directly verified `solveIK`'s `allSolutions` return format (objects with `.joints` rather than raw arrays) by running `npm run sim` and inspecting the actual simulator output.
