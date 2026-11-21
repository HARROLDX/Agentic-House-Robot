"""Short recovery to a previously occupied base pose, using current lidar."""

import math

import numpy as np

from household.navigation import LIDAR, angle


def scan_clear(robot, heading):
    # A circular, tucked base can turn in place. Check a swept, padded
    # footprint against the current spinning scan before each short advance.
    pts = robot.frame["scan"][:, :3] + LIDAR
    unit = np.array([math.cos(heading), math.sin(heading)])
    local = robot.map.base()[:2, :2].T @ unit
    ahead = pts[:, :2] @ local
    across = pts[:, :2] @ np.array([-local[1], local[0]])
    solid = (pts[:, 2] > .075) & (pts[:, 2] < 1.7)
    lane = solid & (ahead > .12) & (abs(across) < .32)
    return len(pts) >= 300 and not np.any(lane & (ahead < .47))


def short_approach(robot, goal):
    # A moved drawer can leave stale occupied cells in the SLAM grid. Only
    # bridge the final metre when a fresh laser scan resolves the whole step.
    for _ in range(10):
        pos = robot.map.base()[:2, 3].copy()
        delta = goal - pos
        distance = np.linalg.norm(delta)
        if distance < .072:
            return
        if distance > 1.35:
            raise RuntimeError("local approach outside local sensor envelope")
        bearing = math.atan2(delta[1], delta[0])
        for offset in (0., .25, -.25, .48, -.48):
            heading = bearing + offset
            if scan_clear(robot, heading):
                break
        else:
            raise RuntimeError("no laser-clear approach to the prior waypoint")
        for _ in range(34):
            error = angle(heading - robot.status()["yaw"])
            if abs(error) < .09:
                break
            robot.step(w=math.copysign(np.clip(2*abs(error), .41, .9), error))
        robot.step()
        facing = robot.map.base()[:2, 0]
        if facing @ np.array([math.cos(heading), math.sin(heading)]) < .973:
            raise RuntimeError("could not face the clear local approach")
        for _ in range(min(13, max(3, math.ceil((distance - .035)/.016)))):
            if not scan_clear(robot, robot.status()["yaw"]):
                break
            robot.step(v=.16)
        robot.step()
        if np.linalg.norm(goal-robot.map.base()[:2, 3]) > distance - .025:
            raise RuntimeError("no measured progress toward the prior waypoint")
    raise RuntimeError("local approach exceeded its local travel budget")


def retrace_options(robot):
    """Return spatially distinct, actually visited goals inside one short hop."""
    position = robot.map.base()[:2, 3]
    options = []
    positions = []
    for stamp in sorted(robot.map.raw):
        if stamp >= robot.map.last:
            continue
        xy = robot.map.base(stamp)[:2, 3]
        distance = float(np.linalg.norm(xy - position))
        if not .16 <= distance <= 1.35:
            continue
        if any(np.linalg.norm(xy - previous) < .18 for previous in positions):
            continue
        positions.append(xy.copy())
        options.append({"stamp": float(stamp), "xy": xy.tolist(), "distance_m": distance})
    return {"options": options, "radius_m": 1.35, "current_xy": position.tolist()}


def retrace_recent(robot):
    """Retreat toward a recently visited pose in this episode using the live lidar guard."""
    options = retrace_options(robot)["options"]
    if not options:
        raise RuntimeError("no distinct nearby earlier SLAM waypoint")
    return retrace_waypoint(robot, max(options, key=lambda item: item["stamp"])["stamp"])


def retrace_waypoint(robot, stamp):
    if robot.held is not None:
        raise RuntimeError("retracing requires an empty gripper")
    if isinstance(stamp, bool) or not isinstance(stamp, (float, int)):
        raise ValueError("stamp must identify a recorded SLAM pose")
    if not math.isfinite(stamp) or stamp not in robot.map.raw or stamp >= robot.map.last:
        raise ValueError("no earlier SLAM pose has this timestamp in the current episode")
    goal = robot.map.base(stamp)[:2, 3].copy()
    distance = float(np.linalg.norm(goal - robot.map.base()[:2, 3]))
    if distance > 1.35:
        raise RuntimeError("recorded waypoint is outside the 1.35 m recovery radius")
    robot.tuck_empty()
    short_approach(robot, goal)
    return {"arrived": True, "stamp": stamp, "xy": goal.tolist(),
            "travel_request_m": distance, "arm": "tucked"}
