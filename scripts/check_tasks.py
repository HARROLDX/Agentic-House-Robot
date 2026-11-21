"""Run each household instruction through Qwen in a fresh Fetch world and score its physical outcome."""
import argparse
import json
import os
from pathlib import Path
from time import time_ns

from household.public_outcome import COMPLETED_STATES
from household.skill_validation import CONTRACTS, CONTRACT_TEXT, ROOT, physical_checks, runtime_digest, task_start
from scripts.agent_loop import checkpoint
from scripts.benchmark import manifest
from scripts.mission import run_agent, start_world, stop_world


def cases():
    instructions = {row["id"]: row["instruction"] for row in json.loads((ROOT / "tasks/household.json").read_text())}
    instructions.update(CONTRACT_TEXT)
    baseline = {row["task"]: row for row in manifest(1)}
    extension_seeds = {"fold-return": 211508, "fold-shirt": 211511, "guide_to_desk_if_bottle_present": 211512}
    for task, instruction in instructions.items():
        for branch, scene in enumerate(dict.fromkeys(CONTRACTS[task])):
            seed = (baseline[task]["seed"] if task in baseline else extension_seeds[task]) + branch
            spawn = task_start(task, seed, 0)
            yield {"task": task, "instruction": instruction, "scenario": scene, "seed": seed, "spawn": spawn}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", action="append", choices=sorted(CONTRACTS))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    data = Path(os.environ["HOUSE_DATA"]).resolve()
    out = data / "benchmarks" / f"local-planner-{time_ns()}"
    out.mkdir(parents=True)
    print(out, flush=True)
    plan = list(cases())
    if args.task:
        plan = [c for key in args.task for c in plan if c["task"] == key]
    report = []
    for item in plan:
        env = dict(os.environ, HOUSE_SCENARIO=item["scenario"], HOUSE_SCENE_SEED=str(item["seed"]))
        env.pop("HOUSE_TEACHER_SOCKET", None)
        runtime = runtime_digest()
        ep = start_world(data, env, item["spawn"])
        result = {**item, "episode": ep.name, "runtime": runtime, "passed": False}
        try:
            try:
                session, state = run_agent(data, env, ["--task", item["instruction"], "--device", args.device,
                                                       "--compose-on-miss"])
                result.update(session=session, state=state["state"])
            except RuntimeError as error:
                result.update(state="interrupted", error=str(error))
            checks = physical_checks(data, ep, item["task"])
            result.update(checks=checks, passed=bool(checks) and all(checks.values())
                          and result["state"] in COMPLETED_STATES)
        finally:
            report.append(result)
            checkpoint(out / "results.json", report)
            stop_world(data, env, ep)
        print(json.dumps(result), flush=True)
    return 0 if all(r["passed"] for r in report) else 1


if __name__ == "__main__":
    raise SystemExit(main())
