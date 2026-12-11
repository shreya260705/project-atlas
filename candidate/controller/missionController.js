/**
 * PROJECT ATLAS — Optimized Dynamic Fault-Resilient Mission Controller (Level 2)
 *
 * Dynamically scans the environment, plans minimum-joint-distance collision-free
 * 3D/joint-space paths around arbitrary obstacles (checking swept collisions for
 * all links, gripper, and carried object), and recovers from sensor uncertainty
 * and gripper slip faults.
 *
 * @param {ReturnType<import('../../packages/robot-tools/index.js').createRobotTools>} tools
 * @param {{ scenarioId?: string, seed?: number }} [context]
 */

function isSegmentFree(tools, fromJoints, toJoints, safetyMargin = 0.005) {
  const res = tools.checkCollision({ fromJoints, toJoints }, { safetyMargin });
  return Boolean(res.ok && !res.data.colliding);
}

function jointDistance(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    sum += Math.abs(a[i] - b[i]);
  }
  return sum;
}

function getAllIKSolutions(tools, position, yaw, seedJoints) {
  const pose = tools.createTopDownPose(position, yaw);
  const ik = tools.solveIK(pose, { seedJoints });
  if (!ik.ok) return [];
  const solutions = Array.isArray(ik.data.allSolutions) && ik.data.allSolutions.length > 0
    ? ik.data.allSolutions.map((s) => (Array.isArray(s) ? s : s.joints))
    : [ik.data.joints];
  return solutions;
}

/**
 * Generates candidate intermediate 3D waypoints for obstacle avoidance.
 * Covers mid-corridor heights, high arcs, inner/outer radial detours, and lateral steps.
 */
function buildCandidateWaypoints(startPos, goalPos) {
  const candidates = [];
  const midX = (startPos[0] + goalPos[0]) / 2;
  const midY = (startPos[1] + goalPos[1]) / 2;

  const zLevels = [0.40, 0.48, 0.56, 0.68, 0.32, 0.78];
  const xLevels = [midX, 0.38, 0.50, 0.62, 0.28, 0.68, 0.20];
  const yLevels = [midY, 0.0, -0.20, 0.20, -0.36, 0.36];

  for (const z of zLevels) {
    candidates.push([midX, midY, z]);
  }
  for (const z of [0.40, 0.52, 0.65, 0.30]) {
    for (const x of xLevels) {
      for (const y of yLevels) {
        candidates.push([x, y, z]);
      }
    }
  }
  return candidates;
}

/**
 * Plans a minimum-joint-distance collision-free sequence of joint configurations
 * from `startJoints` to a valid IK solution for `goalPos` with `goalYaw`.
 */
function planJointPath(tools, startJoints, startPos, goalPos, goalYaw, safetyMargin = 0.005) {
  // 1. Try direct segment to any valid IK branch of the goal
  const goalSolutions = getAllIKSolutions(tools, goalPos, goalYaw, startJoints);
  for (const qGoal of goalSolutions) {
    if (isSegmentFree(tools, startJoints, qGoal, safetyMargin)) {
      return [qGoal];
    }
  }

  // 2. Evaluate all 1-via-point paths and pick the one with minimum joint distance
  const viaPoints = buildCandidateWaypoints(startPos, goalPos);
  const validViaNodes = [];
  let bestPath = null;
  let bestCost = Infinity;

  for (const viaPos of viaPoints) {
    const viaSols = getAllIKSolutions(tools, viaPos, goalYaw, startJoints);
    for (const qVia of viaSols) {
      if (isSegmentFree(tools, startJoints, qVia, safetyMargin)) {
        const d1 = jointDistance(startJoints, qVia);
        validViaNodes.push({ pos: viaPos, joints: qVia, cost: d1 });
        if (d1 < bestCost) {
          const goalFromVia = getAllIKSolutions(tools, goalPos, goalYaw, qVia);
          for (const qGoal of goalFromVia) {
            if (isSegmentFree(tools, qVia, qGoal, safetyMargin)) {
              const totalCost = d1 + jointDistance(qVia, qGoal);
              if (totalCost < bestCost) {
                bestCost = totalCost;
                bestPath = [qVia, qGoal];
              }
              break;
            }
          }
        }
        break;
      }
    }
  }

  if (bestPath) {
    return bestPath;
  }

  // 3. Fallback: 2-via-point search over reachable collision-free via-nodes
  validViaNodes.sort((a, b) => a.cost - b.cost);
  const maxNodes = Math.min(validViaNodes.length, 25);
  for (let i = 0; i < maxNodes; i++) {
    const nodeA = validViaNodes[i];
    for (const viaPosB of viaPoints) {
      const viaBSols = getAllIKSolutions(tools, viaPosB, goalYaw, nodeA.joints);
      for (const qB of viaBSols) {
        if (isSegmentFree(tools, nodeA.joints, qB, safetyMargin)) {
          const goalFromB = getAllIKSolutions(tools, goalPos, goalYaw, qB);
          for (const qGoal of goalFromB) {
            if (isSegmentFree(tools, qB, qGoal, safetyMargin)) {
              return [nodeA.joints, qB, qGoal];
            }
          }
          break;
        }
      }
    }
  }

  throw new Error(
    `Failed to find collision-free path from [${startPos.join(', ')}] to [${goalPos.join(', ')}]`
  );
}

function executeJointPath(tools, path, speedScale = 1.0) {
  for (const joints of path) {
    const res = tools.moveJoints(joints, { speedScale });
    if (!res.ok) {
      throw new Error(`moveJoints failed (${res.code}): ${res.message}`);
    }
  }
}

export async function runMission(tools, context = {}) {
  const env = tools.scanEnvironment().data;
  const targetId = env.destination?.targetObjectId ?? env.objects[0]?.id ?? 'EM-01';
  const targetObj = env.objects.find((o) => o.id === targetId) ?? env.objects[0];
  if (!targetObj) {
    throw new Error(`Target object ${targetId} not found in environment.`);
  }

  const dest = env.destination;
  const startState = tools.getRobotState().data;
  let currentJoints = startState.joints;
  let currentPos = startState.endEffectorPose.position;

  const hoverOffset = 0.09;
  const pickHoverPos = [
    targetObj.position[0],
    targetObj.position[1],
    Math.max(targetObj.position[2] + hoverOffset, 0.17),
  ];

  // 1. Move to pre-grasp hover above EM-01
  const toPickHover = planJointPath(
    tools,
    currentJoints,
    currentPos,
    pickHoverPos,
    targetObj.yaw ?? 0
  );
  executeJointPath(tools, toPickHover, 1.0);

  // 2. Descend linearly and grasp EM-01 with bounded slip recovery
  const maxGraspAttempts = 4;
  let grasped = false;
  let latestObjPose = tools.getObjectPose(targetId).data;
  const graspYaw = latestObjPose.yaw ?? targetObj.yaw ?? 0;

  const descendRes = tools.moveToPose(
    tools.createTopDownPose(latestObjPose.position, graspYaw),
    { mode: 'linear', speedScale: 0.9 }
  );
  if (!descendRes.ok) {
    throw new Error(`Descend to grasp failed (${descendRes.code}): ${descendRes.message}`);
  }

  for (let attempt = 1; attempt <= maxGraspAttempts; attempt++) {
    const closeRes = tools.closeGripper();
    const gripper = tools.inspectGripper().data;

    if (closeRes.ok && gripper.holdingObjectId === targetId) {
      grasped = true;
      break;
    }

    // Recover from GRIPPER_SLIP_FAULT or failed grasp
    tools.openGripper();
    if (attempt < maxGraspAttempts) {
      latestObjPose = tools.getObjectPose(targetId).data;
      const tcpPos = tools.getEndEffectorPose().data.position;
      const dXY = Math.hypot(
        latestObjPose.position[0] - tcpPos[0],
        latestObjPose.position[1] - tcpPos[1]
      );
      if (dXY > 0.015) {
        tools.moveToPose(
          tools.createTopDownPose(latestObjPose.position, latestObjPose.yaw ?? graspYaw),
          { mode: 'linear', speedScale: 0.9 }
        );
      }
    }
  }

  if (!grasped) {
    throw new Error(`Failed to grasp ${targetId} after ${maxGraspAttempts} attempts.`);
  }

  // 3. Lift EM-01 linearly to hover height
  const liftPos = [
    latestObjPose.position[0],
    latestObjPose.position[1],
    pickHoverPos[2],
  ];
  const liftRes = tools.moveToPose(
    tools.createTopDownPose(liftPos, latestObjPose.yaw ?? graspYaw),
    { mode: 'linear', speedScale: 0.9 }
  );
  if (!liftRes.ok) {
    throw new Error(`Lift after grasp failed (${liftRes.code}): ${liftRes.message}`);
  }

  // 4. Plan collision-free transfer to Processing Station B hover
  currentJoints = tools.getJointPositions().data;
  currentPos = tools.getEndEffectorPose().data.position;

  const releaseZ = (dest.surfaceZ ?? 0.04) + (targetObj.size?.[2] ?? 0.08) / 2;
  const destHoverPos = [
    dest.position[0],
    dest.position[1],
    Math.max(releaseZ + hoverOffset, 0.17),
  ];

  const toDestHover = planJointPath(
    tools,
    currentJoints,
    currentPos,
    destHoverPos,
    0
  );
  executeJointPath(tools, toDestHover, 1.0);

  // 5. Descend linearly to safe release height and open gripper
  const placePos = [dest.position[0], dest.position[1], releaseZ];
  const placeRes = tools.moveToPose(
    tools.createTopDownPose(placePos, 0),
    { mode: 'linear', speedScale: 0.9 }
  );
  if (!placeRes.ok) {
    throw new Error(`Descend to place failed (${placeRes.code}): ${placeRes.message}`);
  }

  const openRes = tools.openGripper();
  if (!openRes.ok) {
    throw new Error(`openGripper failed (${openRes.code}): ${openRes.message}`);
  }

  // 6. Retreat linearly to hover height
  const retreatRes = tools.moveToPose(
    tools.createTopDownPose(destHoverPos, 0),
    { mode: 'linear', speedScale: 0.9 }
  );
  if (!retreatRes.ok) {
    throw new Error(`Retreat failed (${retreatRes.code}): ${retreatRes.message}`);
  }

  const missionStatus = tools.getMissionStatus().data;
  return {
    controller: 'dynamic-atlas-l2-optimized',
    scenarioId: env.scenarioId,
    seed: context.seed ?? env.seed,
    missionStatus,
  };
}

export default runMission;
