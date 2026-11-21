"""Trusted acceptance contracts, fresh simulation resets and registry promotion."""
import fcntl
import hashlib
import json
import os
import random
import secrets
import subprocess
from pathlib import Path
from time import time_ns

import numpy as np

from household.experience import remember
from household.motor_policy import ID as MOTOR_ID, WRIST_EFFECTS, motor_id
from household.skill_paths import library_dir
from household.skill_programs import compile_program, fingerprint, program_calls, recovery_rules, run_program
from household.skill_store import SkillStore
from scripts.benchmark import METRICS
from scripts.evaluate import classify, jsonlines, score
from scripts.replay import call

ROOT = Path(__file__).resolve().parents[1]
GUIDE = "guide_to_desk_if_bottle_present"
CONTRACTS = {key: ("standard", "standard") for key in METRICS}
CONTRACTS.update(inventory=("desk", "floor"), tidy=("desk", "floor"))
CONTRACTS[GUIDE] = ("desk", "floor")
CONTRACTS["fold-shirt"] = ("shirt", "shirt")
CONTRACTS["fold-return"] = ("shirt", "shirt")
CONTRACT_TEXT = {
    "fold-return": "Fold the T-shirt in the bedroom, then return to the center of the living room and wait.",
    "fold-shirt": "Travel to the bedroom and fold the T-shirt on the bed.",
    GUIDE: "From the living room, report the remembered support of the bedroom bottle. "
           "Guide the user back to the desk only if that report says the bottle was on it."
}


def contract_terms(contract):
    """Named outcomes or a conjunction of distinct final-state tasks."""
    if not isinstance(contract, str):
        raise ValueError("contract must be a named physical outcome")
    if contract in CONTRACTS:
        return [contract]
    if not contract.startswith("all:"):
        raise ValueError("no trusted physical evaluator for this task")
    terms = contract[4:].split("+")
    if not 2 <= len(terms) <= 4 or len(set(terms)) != len(terms) or any(t not in CONTRACTS for t in terms):
        raise ValueError("combine two to four distinct available physical outcomes")
    if {"fold-shirt", "fold-return"} & set(terms):
        raise ValueError("this scenario has a standalone acceptance test")
    return terms


def allowed_actions(contract):
    families = {
        "delivery": {"pick", "carry", "place"}, "cleanup": {"pick", "carry", "place"},
        "fold-return": {"fold_shirt"},
        "fold-shirt": {"fold_shirt"}, "fetch": {"pick", "carry"}, "tidy": {"pick", "carry", "place"},
        "drawer": {"open_drawer", "close_drawer"}, "leave-open": {"open_drawer"},
    }
    allowed = {"recall", "search_near", "explore", "remember_room", "watch", "look", "status", "settle", "search", "inspect", "dock",
               "navigate_room", "relation", "stow"}
    for term in contract_terms(contract):
        allowed.update(families.get(term, set()))
    return allowed


def compatible_motors(motors, contract):
    if not contract or allowed_actions(contract) & {"pick", "open_drawer", "close_drawer", "fold_shirt"}:
        return motors
    return {name: spec for name, spec in motors.items() if spec["effect"] not in WRIST_EFFECTS}


def motor_menu(motors):
    return {name: {"description": spec["description"], "effect": spec["effect"], "target": spec["target"]}
            for name, spec in motors.items()}


def check_contract(program, contract, *, data=None, motors=None):
    compile_program(program)
    allowed = allowed_actions(contract)
    calls = list(program_calls(program["steps"]))
    if any(MOTOR_ID.fullmatch(c["skill"]) for c in calls):
        if motors is None and data is not None:
            motors = SkillStore(data).motors(runtime_digest())
        definitions = dict(motors or {})
        if "primitive" in program:
            spec = program["primitive"]
            definitions[motor_id(spec)] = spec
        allowed.update(compatible_motors(definitions, contract))
    for call in calls:
        if call["skill"] not in allowed:
            raise ValueError(f"{call['skill']} exceeds the contract's motion capabilities")


def runtime_digest():
    directories = ("perception", "sim", "slam", "planner")
    paths = [p for folder in directories for p in (ROOT / folder).rglob("*")
             if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith(".") and p.suffix != ".pyc"]
    # Learned programs execute primitives directly. Prompt, interface and
    # presentation changes cannot alter an already compiled primitive sequence.
    paths.extend(ROOT / "household" / (name + ".py") for name in
                 ("robot","arm","placement","navigation","spatial","relocation","decisions","wire","shirt",
                  "room_priors","retrace","motor_policy","motor_runtime","skill_programs","skill_validation"))
    paths.extend(ROOT / "scripts" / name for name in ("evaluate.py","evaluate_shirt.py",
                                                      "replay.py","start.sh","services.sh"))
    return fingerprint({str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted(paths)})


def task_start(contract, seed, index):
    center = (2.5, -.2, 0.)
    if contract in ("fold-shirt", "fold-return"):
        center = (1.4, .4, 3.14)
    elif contract in ("inventory", "tidy", "revisit", GUIDE):
        center = (-7.76, .85, 2.40)
    elif contract in ("drawer", "leave-open"):
        center = (5.58, -3.6, 0.)
    elif contract in ("fetch", "delivery") and index % 2 == 0:
        center = (5.12, .50, .55)
    rng = random.Random(seed)
    return [round(c + rng.uniform(-d, d), 5) for c, d in zip(center, (.07, .07, .08))]


def conditional_guide(data, ep, physical):
    from pxr import Usd, UsdGeom
    rows, actions = jsonlines(ep / "evaluator.jsonl"), jsonlines(ep / "agent.jsonl")
    report = next((a for a in actions if a["command"] == {"skill": "relation", "subject": "bottle",
                  "predicate": "on", "reference": "bedroom/desk"} and a["ok"]), None)
    if not report:
        return False
    i = actions.index(report)
    prefix = [p for p in rows if p["t"] <= report["sim_end"] + .005]
    if not prefix:
        return False
    stage = Usd.Stage.Open(str(data / "assets/house.usdc"))
    box = UsdGeom.BBoxCache(0, ["default", "render", "proxy"]).ComputeWorldBound(
        stage.GetPrimAtPath("/House/ReadingDesk_01_001")).ComputeAlignedRange()
    at_report = classify(prefix, actions[:i+1], (np.asarray(box.GetMin()), np.asarray(box.GetMax())))
    if not at_report["inventory_answer_correct"] or any(a["command"]["skill"] in ("pick", "place") for a in actions):
        return False
    subsequent = actions[i+1:]
    if at_report["initially_on_desk"]:
        docked = any(a["ok"] and a["command"] == {"skill": "dock", "label": "bedroom/desk"}
                     and a["result"].get("seen") for a in subsequent)
        return bool(docked and physical["desk_revisited"])
    stayed = all(np.linalg.norm(np.asarray(p["base"][:2]) - [1.4, .4]) < 1.6
                 for p in rows if p["t"] >= report["sim_end"]-.005)
    return stayed and all(a["command"]["skill"] not in ("dock", "navigate_room") for a in subsequent)


def physical_checks(data, ep, contract):
    """Independent whole-task checks shared by admission and the teaching mission."""
    if contract == "fold-return":
        from scripts.evaluate_shirt import score_shirt
        actions = jsonlines(ep / "agent.jsonl")
        rows = jsonlines(ep / "evaluator.jsonl")
        folds = [a["sim_end"] for a in actions if a["command"]["skill"] == "fold_shirt" and a["ok"]]
        arrived = folds and any(a["sim_start"] >= folds[-1] - .005 and a["ok"]
            and a["command"].get("room") == "living" and a["command"]["skill"] == "navigate_room"
            and a["result"].get("arrived") for a in actions)
        last = [r for r in rows if r["t"] >= rows[-1]["t"] - 1.001]
        xy = np.array([r["base"][:2] for r in last])
        stopped = (bool(last) and last[-1]["t"] - last[0]["t"] >= .89
                   and np.linalg.norm(xy - [1.4,.4], axis=1).max() < .65 and np.linalg.norm(np.ptp(xy,axis=0)) < .04)
        return {contract: bool(arrived and stopped and score_shirt(ep)["passed"])}
    if contract == "fold-shirt":
        from scripts.evaluate_shirt import score_shirt
        return {contract: score_shirt(ep)["passed"]}
    physical = score(data, ep)
    return {term: bool(conditional_guide(data, ep, physical) if term == GUIDE else physical[METRICS[term]])
            for term in contract_terms(contract)}


def sandbox(data, program, contract, reuse=False):
    """Only this host routine can read physics and publish to the local registry."""
    check_contract(program, contract, data=data)
    terms = contract_terms(contract)
    runtime = runtime_digest()
    store = SkillStore(data)
    if reuse:
        program = store.resolve(program["name"], runtime, fingerprint(program))
    digest = fingerprint(program)
    root = library_dir(data) / "trials" / f"{time_ns()}-{digest[:8]}"
    root.mkdir(parents=True)
    (root / "program.json").write_text(json.dumps(program, indent=2))
    receipts = []
    starting_task = next((t for t in terms if "desk" in CONTRACTS[t]), terms[0])
    scenarios = CONTRACTS[starting_task]
    if reuse:
        # Independently execute the registered program on a new reset.
        scenarios = scenarios[:1]
    bench = data / "benchmarks"
    bench.mkdir(exist_ok=True)
    with (bench / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seeds = secrets.SystemRandom().sample(range(2**31 - 1), len(scenarios))
        for index, scenario in enumerate(scenarios):
            if subprocess.check_output(["docker", "ps", "-q", "--filter", "label=household.role=sim"]).strip():
                raise RuntimeError("a simulator is already active; validation will not replace it")
            active = data / "active-run"
            before = active.read_text().strip() if active.exists() else ""
            seed = seeds[index]
            pose = task_start(starting_task, seed, index)
            env = dict(os.environ, HOUSE_DATA=str(data), HOUSE_SCENE_SEED=str(seed),
                       HOUSE_SCENARIO=scenario, HOUSE_OBSERVER="0", PYTHONPATH=str(ROOT))
            # These physical contracts specify their own scenes and start poses.
            env.pop("HOUSE_SCENE_FILE", None)
            env.pop("HOUSE_ROOM_PRIORS", None)
            env.pop("HOUSE_UNFAMILIAR", None)
            with (root / f"trial-{index}.log").open("w") as log:
                try:
                    subprocess.run(["bash", "scripts/demo.sh", "--spawn", *map(str, pose)],
                                   cwd=ROOT, env=env, stdout=log, stderr=log, check=True)
                    ep = Path(active.read_text().strip())
                    if str(ep) == before:
                        raise RuntimeError("sandbox did not create a fresh episode")
                    trial_motor = ep / "admission-motor.json"
                    testing_motor = "primitive" in program and not reuse
                    if testing_motor:
                        with trial_motor.open("x") as stream:
                            json.dump(program["primitive"], stream)
                    try:
                        result = run_program(program, lambda cmd: call(ep, cmd))
                    finally:
                        if testing_motor:
                            trial_motor.unlink(missing_ok=True)
                finally:
                    if active.exists() and active.read_text().strip() != before:
                        subprocess.run(["bash", "scripts/stop.sh"], cwd=ROOT, env=env,
                                       stdout=log, stderr=log, check=True)
                checks = physical_checks(data, ep, contract)
                receipt = dict(episode=ep.name, seed=seed, scenario=scenario, spawn=pose, contract=contract,
                               program_sha256=digest, runtime_sha256=runtime, passed=bool(result["ok"] and all(checks.values())),
                               checks=checks, execution_ok=result["ok"], recovery_triggered=result["recovery_triggered"],
                               physics_sha256=hashlib.sha256((ep / "evaluator.jsonl").read_bytes()).hexdigest(),
                               commands_sha256=hashlib.sha256((ep / "agent.jsonl").read_bytes()).hexdigest(),
                               issued=[s["command"] for s in result["trace"]], state=result["state"])
                if "primitive" in program:
                    name = motor_id(program["primitive"])
                    witnesses = [r["result"] for r in result["trace"] if r["command"]["skill"] == name
                                 and r["ok"] and r["result"].get("motor") == name and r["result"]["updates"] > 0]
                    receipt["motor_witnesses"] = witnesses
                    receipt["checks"]["observed_new_motor_effect"] = bool(witnesses)
                    receipt["passed"] = receipt["passed"] and bool(witnesses)
                if contract in ("fold-shirt", "fold-return"):
                    receipt["cloth_sha256"] = hashlib.sha256((ep / "shirt-physics.jsonl").read_bytes()).hexdigest()
                receipts.append(receipt)
                (root / "receipts.json").write_text(json.dumps(receipts, indent=2))
    covered = {rule for receipt in receipts for rule in receipt["recovery_triggered"]}
    untested = sorted(set(recovery_rules(program["steps"])) - covered) if not reuse else []
    passed = all(r["passed"] for r in receipts) and not untested
    if passed and not reuse:
        if runtime_digest() != runtime:
            raise RuntimeError("controller changed during validation")
        store.register_validated(program, runtime, contract, receipts, scenarios)
        for receipt in receipts:
            if not receipt["recovery_triggered"]:
                remember(data, program["description"], receipt["issued"])
    return {"passed": passed, "registered": passed and not reuse, "digest": digest, "trials": receipts, "untested_recoveries": untested}
