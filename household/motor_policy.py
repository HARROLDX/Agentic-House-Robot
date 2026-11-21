"""Bounded scalar Python for teacher-authored feedback controllers."""

import ast
import hashlib
import json
import math
import re
import textwrap

ID = re.compile(r"motor_[a-z][a-z0-9_]{1,31}_[0-9a-f]{16}\Z")
SENSORS = ("tick", "travel", "turn", "wrist_travel", "wx", "wy", "wz",
           "target_x", "target_y", "target_z", "target_known", "front_clear", "rear_clear", "holding")
FUNCTIONS = {"abs": abs, "min": min, "max": max, "atan2": math.atan2, "hypot": math.hypot}
OUTPUTS = {"drive": 2, "wrist": 3, "done": 0, "fail": 0}
EFFECTS = {"base_travel": .12, "base_turn": .20, "wrist_travel": .05,
           "approach_target": .12, "align_target": .20, "reach_toward_target": .05}
WRIST_EFFECTS = {"wrist_travel", "reach_toward_target"}
TARGET_EFFECTS = {"approach_target", "align_target", "reach_toward_target"}
AUTHOR_INTERFACE = {
    "format": {"primitive": {"name": "short_snake_case", "description": "when and how to use it",
                            "effect": "one of the measured_effects", "target": "label or null",
                            "source": "Python function body with numeric assignments, if and return"},
               "program": {"name": "different_task_name", "description": "whole task", "steps": [{"skill": "new_motor"}]}},
    "measured_effects": EFFECTS,
    "inputs": "tick starts at 0; travel and wrist_travel are displacement since entry (m); turn is signed yaw change (rad). "
              "wx/wy/wz are wrist positions in base frame. target_x/y/z are the last observed target in current base frame "
              "(zero if target_known is false). front_clear/rear_clear reflect current lidar. holding is a boolean.",
    "outputs": "Each invocation returns one command. drive(v,w) advances one plant tick (m/s, rad/s; abs limits .18,.65); "
               "wrist(dx,dy,dz) executes a relative Cartesian translation in base meters (norm <= .06, orientation held). "
               "Use only drive for a base effect, only wrist for a wrist effect. done() requires the observed displacement "
               "for the declared effect. approach_target and reach_toward_target require reduced base or wrist distance "
               "to a remembered target; align_target reduces absolute bearing error. fail() ends unsuccessfully. At most 80 updates.",
    "language": "Return an original closed-loop control law. No imports, attributes, loops or I/O. "
                "Scalar + - * /, comparisons, and/or/not and abs/min/max/atan2/hypot are available. "
                "All control inputs are episode-relative robot observations. Use the new_motor call in the task plan. "
                "Both independent admission starts must exercise the new primitive and meet the task goal.",
}


def motor_id(spec):
    raw = json.dumps(spec, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return "motor_" + spec["name"] + "_" + hashlib.sha256(raw.encode()).hexdigest()[:16]


def controller(spec):
    """Compile only an inspected, finite arithmetic syntax tree over scalar sensor arguments."""
    if not isinstance(spec, dict) or set(spec) != {"name", "description", "effect", "target", "source"}:
        raise ValueError("invalid motor definition")
    if not isinstance(spec["name"], str) or not re.fullmatch(r"[a-z][a-z0-9_]{1,31}", spec["name"]):
        raise ValueError("invalid motor name")
    if not isinstance(spec["description"], str) or not 5 <= len(spec["description"]) <= 280:
        raise ValueError("invalid motor description")
    if not isinstance(spec["effect"], str) or spec["effect"] not in EFFECTS:
        raise ValueError("unknown measured motor effect")
    if spec["target"] is not None and (not isinstance(spec["target"], str) or
            not re.fullmatch(r"(?:[a-z][a-z0-9 -]{0,44}/)?[a-z][a-z0-9 -]{0,44}", spec["target"])):
        raise ValueError("invalid public target label")
    if spec["effect"] in TARGET_EFFECTS and not spec["target"]:
        raise ValueError("target-relative effect requires a target label")
    source = spec["source"]
    if not isinstance(source, str) or not 1 <= len(source.encode()) <= 4096:
        raise ValueError("invalid motor source size")
    try:
        body = ast.parse(textwrap.dedent(source)).body
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("invalid motor syntax") from exc
    tree = ast.Module(body=body, type_ignores=[])
    nodes = list(ast.walk(tree))
    if not body or len(nodes) > 320:
        raise ValueError("motor body is empty or too complex")
    locals_ = set()
    for node in nodes:
        if isinstance(node, ast.Assign):
            if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
                raise ValueError("assign scalar local variables only")
            name = node.targets[0].id
            if not re.fullmatch("[a-z][a-z0-9_]{0,31}", name) or name in (*SENSORS, *OUTPUTS, *FUNCTIONS):
                raise ValueError("invalid motor local variable")
            locals_.add(name)
    # No dynamic calls, Python objects, indexing, strings, mutation of inputs or unbounded arithmetic.
    allowed = (ast.Module, ast.Assign, ast.If, ast.Return, ast.Name, ast.Store, ast.Load, ast.Constant,
               ast.Call, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.Add, ast.Sub, ast.Mult,
               ast.Div, ast.UAdd, ast.USub, ast.Not, ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt,
               ast.LtE, ast.Gt, ast.GtE)
    returns = {id(n.value) for n in nodes if isinstance(n, ast.Return)}
    callees = {id(n.func) for n in nodes if isinstance(n, ast.Call)}
    for node in nodes:
        if not isinstance(node, allowed):
            raise ValueError("unsupported motor syntax: " + type(node).__name__)
        if isinstance(node, ast.Constant):
            if type(node.value) not in (int, float) or not -1e6 <= node.value <= 1e6:
                raise ValueError("expected bounded numeric literal")
            node.value = float(node.value)
        if isinstance(node, ast.Name) and id(node) not in callees and node.id not in locals_ and node.id not in SENSORS:
            raise ValueError("unknown scalar: " + node.id)
        if isinstance(node, ast.Return) and not isinstance(node.value, ast.Call):
            raise ValueError("return a motor command")
        if isinstance(node, ast.Call):
            names = OUTPUTS if id(node) in returns else FUNCTIONS
            if not isinstance(node.func, ast.Name) or node.func.id not in names or node.keywords:
                raise ValueError("unknown controller function or misplaced motor output")
            if id(node) in returns and len(node.args) != OUTPUTS[node.func.id]:
                raise ValueError("invalid motor output arity")
            if id(node) in returns and node.func.id in ("drive", "wrist"):
                if (node.func.id == "wrist") != (spec["effect"] in WRIST_EFFECTS):
                    raise ValueError("motor output differs from declared actuator")
    # Build the signature ourselves; only the inspected statements become function code.
    module = ast.parse("def control(" + ",".join(SENSORS) + "): pass")
    module.body[0].body = body
    namespace = {"__builtins__": {}, **FUNCTIONS}
    for name in OUTPUTS:
        namespace[name] = lambda *args, op=name: (op, args)
    try:
        code = compile(module, "<simulation motor>", "exec")
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("invalid motor control flow") from exc
    exec(code, namespace)
    return namespace["control"]
