"""Choose a wrist pose over the visible, reachable part of a detected desktop."""
import json

import numpy as np
from scipy.spatial import ConvexHull, QhullError


def desk_release_poses(arm, joints, desk, held_points=None):
    """Return an approach pose and a drop pose in the current base frame.

    desk comes from a fresh RGB-D segmentation in this frame. held_points, when
    available, are bottle depth samples saved in the gripper frame at contact.
    """
    surface = float(desk["base"][2])
    points = np.asarray(desk["points"], dtype=float)
    patch = points[np.abs(points[:, 2] - surface) < .045, :2]
    if len(patch) < 8:
        raise RuntimeError("insufficient observed tabletop for placement")
    try:
        planes = ConvexHull(patch).equations
    except QhullError as exc:
        raise RuntimeError("observed tabletop footprint is degenerate") from exc

    wrist = arm.fk(joints)
    relative = np.asarray(held_points) if held_points is not None else np.empty((0, 3))
    if len(relative) >= 12:
        rotated = relative @ wrist[:3, :3].T
        offset = np.median(rotated[:, :2], axis=0)
        bottom = float(np.quantile(rotated[:, 2], .04))
        radius = float(np.quantile(np.linalg.norm(rotated[:, :2] - offset, axis=1), .9))
        clearance = float(np.clip(radius + .026, .063, .11))
        height = surface - bottom + .027
    else:
        offset = np.zeros(2)
        clearance = .077
        height = surface + .115

    # Search within the measured hull. Favor the accessible part of a broad
    # table while keeping the bottle well inside every observed edge.
    xs, ys = np.meshgrid(*(np.arange(lo, hi + .001, .035) for lo, hi in zip(patch.min(0), patch.max(0))))
    sites = np.column_stack((xs.ravel(), ys.ravel()))
    interior = -(sites @ planes[:, :2].T + planes[:, -1]).max(axis=1)
    sites = sites[interior >= clearance]
    if not len(sites):
        raise RuntimeError("tabletop lacks a sufficiently wide observed release area")
    hand_sites = sites - offset
    target_distance = np.abs(np.linalg.norm(hand_sites, axis=1) - .62)
    center_distance = np.linalg.norm(sites - np.median(patch, axis=0), axis=1)
    order = np.argsort(target_distance + .16 * center_distance)
    visited = []
    for index in order:
        xy = hand_sites[index]
        if any(np.linalg.norm(xy - old) < .075 for old in visited):
            continue
        visited.append(xy)
        drop = wrist.copy()
        drop[:3, 3] = [*xy, height]
        approach = drop.copy()
        approach[2, 3] += .085
        above_q = arm.solve(approach, joints)
        if above_q is not None and arm.solve(drop, above_q) is not None:
            return approach, drop
    raise RuntimeError("visible safe release area is beyond the wrist workspace")


def find_room_desk(robot, room):
    """Actively compare desktop observations after arriving at a room entrance."""
    from household.navigation import ROOMS

    base = robot.map.base()[:2, 3]
    into_room = np.asarray(ROOMS[room]) - base
    distance = np.linalg.norm(into_room)
    heading = float(np.arctan2(into_room[1], into_room[0])) if distance > .3 else robot.status()["yaw"]
    candidates = []
    original_memory = dict(robot.memory)
    selected = None
    watching = robot.watch
    robot.watch = []
    try:
        robot.step(rgb=True, tilt_deg=17.)
        for offset in (0., -.69, .69, -1.38, 1.38, -2.1, 2.1, np.pi):
            robot.face(heading + offset)
            detection = robot.inspect("desk")
            if not detection["seen"]:
                continue
            record = robot.memory["desk"]
            center = np.asarray(record["base"])
            if record["room_hint"] != room or not .57 <= center[2] <= .93 or np.linalg.norm(center[:2]) < .52:
                continue
            pts = np.asarray(record["points"])
            top = pts[np.abs(pts[:, 2] - center[2]) < .045, :2]
            if len(top) < 8:
                continue
            try:
                area = ConvexHull(top).volume
            except QhullError:
                continue
            if area < .095:
                continue
            quality = record["score"] + .15 * min(area, .7) + .07 * np.cos(offset)
            candidates.append((quality, record, detection))
        if not candidates:
            return {"seen": False, "label": "desk", "allow_memory_fallback": False}
        _, selected, detection = max(candidates, key=lambda item: item[0])
        return detection
    finally:
        # inspect() records candidates as it scans. Commit only the chosen
        # observation; a failed sweep must not publish rejected furniture.
        robot.memory.clear()
        robot.memory.update(original_memory)
        if selected is not None:
            robot.memory["desk"] = robot.memory[room + "/desk"] = selected
        robot.watch = watching
        (robot.ep / "memory.json").write_text(json.dumps(robot.memory, indent=2))
