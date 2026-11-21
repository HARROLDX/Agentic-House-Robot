"""Run a learned motor in the Isaac controller, using only robot-side measurements."""
import json
import math

import numpy as np

from household.retrace import scan_clear
from household.motor_policy import EFFECTS, TARGET_EFFECTS, controller, motor_id
from household.navigation import act, angle


def resolve_motor(robot, name):
    # Only the admission host installs a candidate, in the fresh world that it owns.
    trial = robot.ep / "admission-motor.json"
    if trial.is_file():
        spec = json.loads(trial.read_text())
        if motor_id(spec) == name:
            return spec
    from household.skill_store import SkillStore
    from household.skill_validation import runtime_digest

    if not hasattr(robot, "motor_runtime"):
        robot.motor_runtime = runtime_digest()
    motors = SkillStore(robot.data).motors(robot.motor_runtime)
    if name not in motors:
        raise ValueError("motor has no admission receipt for this controller and skill library")
    return motors[name]


def target_error(effect, target, wrist_xyz):
    if effect == "approach_target":
        return math.hypot(target[0], target[1])
    if effect == "align_target":
        return abs(math.atan2(target[1], target[0]))
    return float(np.linalg.norm(target - wrist_xyz))


def execute_motor(robot, spec):
    policy = controller(spec)
    start_stamp = robot.map.last
    wrist0 = robot.arm.fk(robot.armq())[:3, 3].copy()
    target = spec["target"]
    effect = spec["effect"]
    witness = robot.memory.get(target)
    if effect in TARGET_EFFECTS and (witness is None or target == robot.held):
        raise ValueError("target-relative motor requires a remembered external target")
    try:
        for tick in range(81):
            base = robot.map.base()
            start = robot.map.base(start_stamp)
            yaw0 = math.atan2(start[1, 0], start[0, 0])
            yaw = math.atan2(base[1, 0], base[0, 0])
            wrist = robot.arm.fk(robot.armq())
            travel = float(np.linalg.norm(base[:2, 3] - start[:2, 3]))
            turn = angle(yaw - yaw0)
            wrist_travel = float(np.linalg.norm(wrist[:3, 3] - wrist0))
            known = target is not None and target in robot.memory
            target_pos = act(np.linalg.inv(base), robot.location(target)) if known else np.zeros(3)
            front = scan_clear(robot, yaw)
            rear = scan_clear(robot, yaw + math.pi)
            sensors = (tick, travel, turn, wrist_travel, *wrist[:3, 3], *target_pos, known, front, rear, bool(robot.held))
            if not all(math.isfinite(value) for value in sensors):
                raise ValueError("invalid motor sensor reading")
            try:
                decision = policy(*map(float, sensors))
            except (ArithmeticError, ValueError, TypeError, UnboundLocalError) as exc:
                raise ValueError(f"motor control law failed: {exc}") from exc
            if decision is None:
                raise ValueError("controller ended without returning an action")
            op, args = decision
            if not all(math.isfinite(arg) for arg in args):
                raise ValueError("nonfinite motor command")
            if op == "done":
                if effect in TARGET_EFFECTS:
                    # Reproject the same original observation for both endpoints after SLAM updates.
                    anchor = act(robot.map.base(witness["stamp"]), np.asarray(witness["base"]))
                    initial_error = target_error(effect, act(np.linalg.inv(start), anchor), wrist0)
                    observed = initial_error - target_error(effect, act(np.linalg.inv(base), anchor), wrist[:3, 3])
                else:
                    observed = {"base_travel": travel, "base_turn": abs(turn), "wrist_travel": wrist_travel}[effect]
                if not math.isfinite(observed) or tick == 0 or observed < EFFECTS[effect]:
                    raise ValueError("controller reported completion before its effect was observed")
                return {"motor": motor_id(spec), "effect": effect, "observed": observed, "updates": tick}
            if op == "fail" or tick == 80:
                raise ValueError("motor stopped without completing its measured effect")
            if op == "drive":
                v, w = args
                if abs(v) > .18 or abs(w) > .65 or (v > 0 and not front) or (v < 0 and not rear):
                    raise ValueError("base command exceeds velocity or lidar clearance limits")
                robot.step(v=v, w=w)
            elif op == "wrist":
                if np.linalg.norm(args) > .06:
                    raise ValueError("wrist command exceeds Cartesian step limit")
                goal = wrist.copy()
                goal[:3, 3] += args
                robot.arm_to(goal)
                if robot.held:
                    robot.check_grip()
    finally:
        robot.step()
