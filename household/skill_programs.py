"""Compile and interpret bounded, observation-dependent programs over the robot API."""
import hashlib
import json
import math
import re

from household.motor_policy import ID as MOTOR_ID, controller, motor_id

ROOM_NAME = re.compile(r"[a-z][a-z0-9]*(?:[ -][a-z0-9]+)*\Z")
STATES = ("consistent", "contradicted", "unknown")
# Each primitive accepts only these arguments. Motion capabilities are named
# skills implemented by the controller, never raw joints or lateral velocities.
PRIMITIVES = {
    "recall": {"label":"label", "before":"stamp"},
    "explore": {}, "remember_room": {"room": "room"},
    "search_near": {"reference": "label", "label": "label"},
    "status": {}, "settle": {}, "carry": {}, "stow": {}, "fold_shirt": {},
    "watch": {"labels": "labels"}, "look": {"tilt_deg": "tilt", "radians": "turn"},
    "navigate_room": {"room": "room", "center": "bool"},
    "retrace_recent": {}, "retrace_options": {}, "retrace_waypoint": {"stamp": "stamp"},
    "inspect": {"label": "label"}, "search": {"label": "label"}, "dock": {"label": "label"},
    "pick": {"label": "label"}, "place": {"label": "label"},
    "open_drawer": {"label": "label"}, "close_drawer": {"label": "label"},
    "relation": {"subject": "label", "predicate": "predicate", "reference": "label"},
}
OPTIONAL = {"recall": {"before"}, "navigate_room": {"center"}, "look": {"tilt_deg", "radians"}, "open_drawer": {"label"}, "close_drawer": {"label"}}
# These operations can be reissued after a fresh observation or a changed approach.
RETRYABLE = {"search", "inspect", "search_near", "dock", "navigate_room"}
MAX_CALLS = 24
NAME = re.compile(r"[a-z][a-z0-9_]{2,47}\Z")
LABEL = re.compile(r"(?:[a-z][a-z0-9 -]{0,44}/)?[a-z][a-z0-9 -]{0,44}\Z")


# These motor skills have a separate observation-based outcome even when the RPC itself succeeds.
OBSERVED_RESULT = {"fold_shirt": "folded"}


def action_succeeded(command, result):
    field = OBSERVED_RESULT.get(command["skill"])
    return (result.get("seen") is not False and result.get("arrived") is not False
            and (field is None or result.get(field) is True))


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def valid_value(kind, value):
    if kind == "label":
        return isinstance(value, str) and LABEL.fullmatch(value) is not None
    if kind == "labels":
        return isinstance(value, list) and len(value) <= 8 and all(valid_value("label", s) for s in value)
    if kind == "bool":
        return type(value) is bool
    if kind == "room":
        return isinstance(value, str) and len(value) <= 45 and ROOM_NAME.fullmatch(value) is not None
    if kind == "turn":
        return type(value) in (float, int) and math.isfinite(value) and abs(value) <= math.pi
    if kind == "stamp":
        return type(value) in (float, int) and math.isfinite(value) and value >= 0
    if kind == "tilt":
        return type(value) in (float, int) and math.isfinite(value) and -15 <= value <= 65
    return kind == "predicate" and value == "on"


def validate_call(command):
    if not isinstance(command, dict) or not isinstance(command.get("skill"), str):
        raise ValueError("expected a named skill call")
    fields = {} if MOTOR_ID.fullmatch(command["skill"]) else PRIMITIVES.get(command["skill"])
    supplied = set(command) - {"skill"}
    if (fields is None or not supplied <= set(fields) or
            not (set(fields) - OPTIONAL.get(command["skill"], set())) <= supplied):
        raise ValueError(f"unavailable skill or arguments: {command['skill']}")
    for key in supplied:
        if not valid_value(fields[key], command[key]):
            raise ValueError(f"invalid {key} for {command['skill']}")
    return command


def program_calls(steps):
    """Worst-case public dispatch sequence, including a single retry after recovery."""
    for step in steps:
        if "when" in step:
            yield from program_calls(step["then"])
        elif "retry" in step:
            yield step["retry"]
            yield from program_calls(step["after"])
            yield step["retry"]
        else:
            yield step


def compile_program(program):
    """Validate declarative skill code without eval, imports, loops, or I/O."""
    if not isinstance(program, dict) or set(program) - {"primitive", "lesson"} != {"name", "description", "steps"}:
        raise ValueError("a program needs name, description and steps")
    name, description = program["name"], program["description"]
    if not isinstance(name, str) or not NAME.fullmatch(name) or name in PRIMITIVES:
        raise ValueError("invalid or reserved skill name")
    if MOTOR_ID.fullmatch(name):
        raise ValueError("motor names are reserved for versioned controller primitives")
    if "lesson" in program:
        lesson = program["lesson"]
        if not isinstance(lesson, dict) or set(lesson) != {"when", "procedure", "verify"}:
            raise ValueError("lesson needs when, procedure and verify")
        if any(not isinstance(v, str) or not 1 <= len(v.strip()) <= 280 for v in lesson.values()):
            raise ValueError("lesson fields must be short observable instructions")
    if "primitive" in program:
        controller(program["primitive"])
    if not isinstance(description, str) or not 5 <= len(description.strip()) <= 280:
        raise ValueError("invalid description")
    if len(canonical(program).encode()) > 8192:
        raise ValueError("program too large")

    def check(steps, has_relation=False, depth=0):
        if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_CALLS or depth > 2:
            raise ValueError("invalid program length or branch depth")
        count = 0
        for step in steps:
            if isinstance(step, dict) and "when" in step:
                if set(step) != {"when", "then"} or step["when"] not in STATES or not has_relation:
                    raise ValueError("a branch needs an earlier support observation on this path")
                count += check(step["then"], has_relation, depth + 1)
            elif isinstance(step, dict) and "retry" in step:
                if set(step) != {"retry", "after"}:
                    raise ValueError("a recovery needs retry and after")
                command = validate_call(step["retry"])
                if command["skill"] not in RETRYABLE:
                    raise ValueError("only observation and navigation calls can be retried")
                count += 2 + check(step["after"], has_relation, depth + 1)
            else:
                validate_call(step)
                has_relation |= step["skill"] == "relation"
                count += 1
        return count
    if check(program["steps"]) > MAX_CALLS:
        raise ValueError("primitive call budget exceeded")
    if "primitive" in program and not any(s["skill"] == motor_id(program["primitive"]) for s in program_calls(program["steps"])):
        raise ValueError("the candidate task never calls its new motor")
    return program


def recovery_rules(steps, prefix=()):
    for index, step in enumerate(steps):
        path = (*prefix, index)
        if "retry" in step:
            yield ".".join(map(str, path))
            yield from recovery_rules(step["after"], path)
        elif "when" in step:
            yield from recovery_rules(step["then"], path)


def run_program(program, call):
    compile_program(program)
    trace = []
    state = None

    triggered = set()

    def issue(step):
        nonlocal state
        reply = call(step)
        if not isinstance(reply, dict) or reply.get("ok") is not True:
            trace.append({"command": step, "ok": False, "detail": str(reply)[:300]})
            return False
        result = reply["result"]
        trace.append({"command": step, "ok": True, "result": result})
        if not action_succeeded(step, result):
            return False
        if step["skill"] == "relation":
            state = result.get("state")
            if state not in STATES:
                raise RuntimeError("malformed support reply")
        return True

    def execute(steps, prefix=()):
        for index, step in enumerate(steps):
            path = (*prefix, index)
            if "when" in step:
                if state == step["when"] and not execute(step["then"], path):
                    return False
            elif "retry" in step:
                if not issue(step["retry"]):
                    triggered.add(".".join(map(str, path)))
                    if not execute(step["after"], path) or not issue(step["retry"]):
                        return False
            elif not issue(step):
                return False
        return True

    ok = execute(program["steps"])
    return {"ok": ok, "state": state, "trace": trace, "program_sha256": fingerprint(program),
            "recovery_triggered": sorted(triggered)}
