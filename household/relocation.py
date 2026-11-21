"""Trace a handled object through a grasp, release and later RGB-D confirmation."""
import numpy as np

from household.navigation import ROOMS, act
from household.spatial import relation


def world_point(mapping, record):
    return act(mapping.base(record["stamp"]), record["base"])


def nearest_room(xyz, rooms=ROOMS):
    return min(rooms, key=lambda name: np.linalg.norm(xyz[:2] - rooms[name]))


def resolve_retrieval(mapping, memory, transfers, held, subject, room, rooms=ROOMS):
    """Read only the latest custody record for this label in this episode."""
    if not isinstance(room, str) or room not in rooms or not isinstance(subject, str) or not subject or "/" in subject:
        raise ValueError("provide an unqualified object label and its requested source room")
    reply = {"subject":subject, "requested_room":room}
    transfer = next((t for t in reversed(transfers) if t["subject"] == subject), None)
    if held == subject:
        return dict(reply, selected="inspect", held=subject, reason="the gripper already holds the requested object")
    if transfer is None:
        return dict(reply, selected="untracked", reason="no recorded grasp for this label")
    origin = transfer["origin"]
    origin_room = nearest_room(world_point(mapping, origin), rooms)
    evidence = {"origin_room":origin_room, "origin_stamp":origin["stamp"], "pick_stamp":transfer["pick_stamp"]}
    reply["evidence"] = evidence
    released = transfer.get("release")
    if not released:
        return dict(reply, selected="inspect", reason="no subsequent release was recorded for this grasp")
    if not (origin["stamp"] <= transfer["pick_stamp"] < released["stamp"]
            and transfer["pick_stamp"] <= transfer["target"]["stamp"] <= released["stamp"]):
        return dict(reply, selected="inspect", reason="grasp and release timestamps do not establish a transfer")
    destination = nearest_room(world_point(mapping, released), rooms)
    surface = transfer["surface"]
    evidence.update(release_stamp=released["stamp"], release_room=destination, surface=surface)
    # A transfer proves a source conflict only for the room where this object was grasped.
    if room != origin_room and room != destination and any(
            t["subject"] == subject and nearest_room(world_point(mapping, t["origin"]), rooms) == room
            for t in transfers):
        return dict(reply, selected="inspect", reason="an earlier transfer used this source; instance continuity is uncertain")
    if room != origin_room or room == destination:
        return dict(reply, selected="untracked", reason="no transfer out of the requested source room")
    if surface not in ("desk","table","countertop","mat"):
        return dict(reply, selected="inspect", reason="release support has no tabletop postcondition")
    item = memory.get(subject)
    # The room-qualified entry survives observations of furniture in other rooms.
    support = memory.get(destination + "/" + surface)
    if not all(record and len(record.get("points", ())) and record["stamp"] > released["stamp"]
               for record in (item, support)):
        return dict(reply, selected="inspect", reason="need post-release RGB-D observations of object and target support")
    item_xyz = world_point(mapping, item)
    offset = float(np.linalg.norm(item_xyz - world_point(mapping, released)))
    evidence.update(subject_stamp=item["stamp"], reference_stamp=support["stamp"], release_distance_m=round(offset, 3))
    if (nearest_room(item_xyz, rooms) != destination or nearest_room(world_point(mapping, support), rooms) != destination
            or offset > .28):
        return dict(reply, selected="inspect", reason="latest observation does not match the released object")
    on = relation(mapping, item, support, "on")
    evidence["on"] = on
    # Both observations must identify the targeted surface. This prevents a nearby
    # equal-height surface from inheriting the transfer when only the label agrees.
    target_on = relation(mapping, item, transfer["target"], "on")
    evidence["on_target_at_release"] = target_on
    if on["state"] != "consistent" or target_on["state"] != "consistent":
        return dict(reply, selected="inspect", reason="reprojected observations do not confirm the target support")
    return dict(reply, selected="clarify", last_confirmed={"room":destination, "support":surface,
                "stamp":item["stamp"]})
