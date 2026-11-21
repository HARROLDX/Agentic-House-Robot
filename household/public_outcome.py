"""Decide when an entire registered instruction has a public, observed outcome."""
from math import dist, isfinite

from household.skill_validation import GUIDE, contract_terms


COMPLETED_STATES = {"public_postconditions_met", "agent_reported_done"}
SUPPORT = {"skill": "relation", "subject": "bottle", "predicate": "on", "reference": "bedroom/desk"}
RELOCATES = {"navigate_room", "dock", "pick", "place", "close_drawer", "open_drawer",
             "explore", "search_near", "retrace_recent", "retrace_waypoint"}


def relocates(skill):
    return skill in RELOCATES or skill.startswith("motor_")


def point(value, n):
    return (isinstance(value, (list, tuple)) and len(value) >= n
            and all(isinstance(v, (int, float)) and isfinite(v) for v in value[:n]))


def seen(row, skill, label):
    command, reply = row["command"], row.get("result", {})
    return (command.get("skill") == skill and command.get("label") == label and reply.get("seen") is True
            and reply.get("label") == label.split("/")[-1] and point(reply.get("xyz"), 3))


def arrived(row, room, rooms):
    xy = row["result"].get("xy")
    return (row["command"].get("skill") == "navigate_room" and row["command"].get("room") == room
            and row["result"].get("arrived") is True and point(xy, 2)
            and room in rooms and dist(xy[:2], rooms[room][:2]) < 1.6)


def observed_report(trace, rooms, guide):
    # The first exact query is the user's report. A later query may be from another room.
    query = next((i for i, row in enumerate(trace) if row["command"] == SUPPORT), None)
    if query is None:
        return None
    evidence = trace[query]["result"]
    relation = evidence.get("state")
    if (relation not in ("consistent", "contradicted") or evidence.get("predicate") != "on"
            or not point([evidence.get("subject_stamp"), evidence.get("reference_stamp")], 2)):
        return None
    if any(row["command"]["skill"] in ("pick", "place", "open_drawer", "close_drawer") for row in trace):
        return None
    arrival = next((i for i in reversed(range(query)) if relocates(trace[i]["command"]["skill"])), None)
    if arrival is None or not arrived(trace[arrival], "living", rooms):
        return None
    freeze = next((i for i in reversed(range(arrival)) if trace[i]["command"]["skill"] == "watch"), None)
    if freeze is None or trace[freeze]["command"].get("labels") != [] or trace[freeze]["result"].get("watch") != []:
        return None
    if any(row["command"]["skill"] in {"search", "inspect", "watch", "dock"} for row in trace[freeze+1:query]):
        return None
    sightings = {}
    for label in ("desk", "bottle"):
        index = next((i for i in reversed(range(freeze))
                      if any(seen(trace[i], skill, label) for skill in ("search", "inspect"))), None)
        if index is None:
            return None
        xyz = trace[index]["result"]["xyz"]
        if min(rooms, key=lambda name: dist(xyz[:2], rooms[name][:2])) != "bedroom":
            return None
        sightings[label] = index + 1

    # Dock can move the base. A successful initial arrival alone says nothing about the endpoint.
    moves = [(i, trace[i]) for i in range(query + 1, len(trace))
             if relocates(trace[i]["command"]["skill"])]
    proof = {"observation_calls": sightings, "watch_disabled_call": freeze + 1,
             "living_arrival_call": arrival + 1, "support_call": query + 1,
             "support": evidence, "living_xy": trace[arrival]["result"]["xy"]}
    if guide and relation == "consistent":
        if (len(moves) != 2 or not arrived(moves[0][1], "bedroom", rooms)
                or not seen(moves[1][1], "dock", "bedroom/desk")):
            return None
        proof.update(bedroom_arrival_call=moves[0][0]+1, desk_dock_call=moves[1][0]+1,
                     final_location="bedroom/desk")
        return {"report": "From the living room, I checked my earlier observations: the mustard bottle "
                          "was on the bedroom desk. I returned to that desk and saw it again.", "evidence": proof}
    if moves:
        return None
    proof["final_location"] = "living"
    finding = "was on" if relation == "consistent" else "was off"
    report = f"From the living room, I checked my earlier observations: the mustard bottle {finding} the bedroom desk."
    if guide:
        report += " I stayed in the living room."
    return {"report": report, "evidence": proof}


def bedroom_fold_observed(calls, episode):
    """Check the last fold reply and the most recent room arrival in this episode."""
    history = [row for row in calls if row["episode"] == str(episode)]
    if not history or history[-1]["command"] != {"skill": "fold_shirt"}:
        return None
    fold = history[-1]["reply"]
    if not fold.get("ok") or fold.get("result", {}).get("folded") is not True:
        return False
    for row in reversed(history[:-1]):
        if row["command"].get("skill") == "navigate_room":
            reply = row["reply"]
            return (row["command"].get("room") == "bedroom" and reply.get("ok") is True
                    and reply.get("result", {}).get("arrived") is True)
    return False


def manipulation_outcome(contract, trace, public_rooms):
    """Verify the observed end of a cabinet transfer or fold-and-return program."""
    if not trace or any(row.get("ok") is not True for row in trace):
        return None
    if (not isinstance(public_rooms, dict) or not {"bedroom", "living"} <= public_rooms.keys()
            or not all(point(xy, 2) for xy in public_rooms.values())):
        return None
    if contract == "fold-return":
        last_fold = next((i for i in reversed(range(len(trace))) if trace[i]["command"]["skill"] == "fold_shirt"
                          and trace[i]["result"].get("folded") is True), None)
        moves = [(i, r) for i, r in enumerate(trace) if relocates(r["command"]["skill"])]
        if last_fold is not None and moves:
            index, final = moves[-1]
            settled = any(r["command"]["skill"] == "settle" and r["result"].get("settled_seconds", 0) >= 1
                          and r["result"].get("held", "unknown") is None for r in trace[index+1:])
            in_bedroom = any(i < last_fold and arrived(r, "bedroom", public_rooms) for i, r in moves)
            if (in_bedroom and last_fold < index and settled and arrived(final, "living", public_rooms)
                    and dist(final["result"]["xy"][:2], public_rooms["living"][:2]) <= .45):
                return {"report": "I folded the bedroom shirt and am waiting in the living room center.",
                        "evidence": {"fold_call": last_fold + 1, "return_call": index + 1, "settled": True}}
    return None


def missing_transfer(contract, history):
    """A transfer report needs a matching observed release during this instruction."""
    if not contract:
        return None
    targets = {"delivery": ("bottle", "desk"), "cleanup": ("cardboard box", "green wastebasket")}
    for term in contract_terms(contract):
        if term not in targets:
            continue
        obj, support = targets[term]
        for row in history:
            reply = row.get("reply") or {}
            result = reply.get("result") or {}
            if (row["command"].get("skill") == "place" and reply.get("ok") is True
                    and result.get("released") == obj and result.get("target", "").split("/")[-1] == support):
                break
        else:
            return f"No successful release of the {obj} at the {support} was observed during this instruction."
    return None


def finished_desk_task(contract, trace, rooms):
    """Interpret the public receipts of a completed desk program before requesting another action."""
    if (not trace or any(not row.get("ok") for row in trace) or trace[-1]["command"] != {"skill": "settle"}
            or trace[-1]["result"].get("held", "unknown") is not None
            or trace[-1]["result"].get("settled_seconds", 0.) < 1.):
        return None
    if contract == "revisit":
        journey = [r for r in trace if r["command"]["skill"] in ("search", "navigate_room", "dock")]
        if (len(journey) == 4 and seen(journey[0], "search", "desk") and arrived(journey[1], "living", rooms)
                and arrived(journey[2], "bedroom", rooms) and seen(journey[3], "dock", "bedroom/desk")
                and dist(journey[0]["result"]["xyz"], journey[3]["result"]["xyz"]) < .65):
            return "I saw the desk, visited the living room, and returned to the same bedroom desk."
    if contract == "tidy":
        observations = [r["result"].get("state") for r in trace if r["command"] == SUPPORT]
        moves = [r for r in trace if r["command"]["skill"] in ("pick", "place")]
        if observations == ["consistent"] and not moves:
            return "I observed the bottle on the bedroom desk and left it there."
        if (observations == ["contradicted", "consistent"] and len(moves) == 2
                and moves[0]["result"].get("lifted") == "bottle" and moves[1]["result"].get("released") == "bottle"
                and moves[1]["result"].get("target") == "desk"):
            return "I moved the bottle onto the bedroom desk and observed it there after release."
    return None


def registered_outcome(contract, version, result, public_rooms):
    """Only a digest resolved by the registry and a supported whole-task proof can finish a mission."""
    if (not contract or set(contract_terms(contract)) != set(contract_terms(version["contract"]))
            or not result.get("ok") or version.get("digest") != result.get("program_sha256")):
        return None
    trace = result["trace"]
    if not trace:
        return None
    for i, row in enumerate(trace):
        if row.get("ok") is True and isinstance(row.get("result"), dict):
            continue
        # A recovered visual miss provides no sighting. Preserve its original index and
        # accept evidence only from an actual successful repeat before the report.
        command = row["command"]
        if not result.get("recovery_triggered") or command.get("skill") not in ("search", "inspect"):
            return None
        for later in trace[i + 1:]:
            if later["command"] == SUPPORT:
                return None
            if later["command"] == command and later.get("ok") and later.get("result", {}).get("seen") is True:
                break
        else:
            return None
    if contract == "fold-return":
        return manipulation_outcome(contract, trace, public_rooms)
    if (not isinstance(public_rooms, dict) or not {"bedroom", "living"} <= public_rooms.keys()
            or not all(point(xy, 2) for xy in public_rooms.values())):
        return None
    if contract in (GUIDE, "inventory"):
        return observed_report(trace, public_rooms, guide=contract == GUIDE)
    # Other contracts need their own observable proof, e.g. a release does not establish bin containment.
    return None
