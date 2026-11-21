"""Run successive natural-language instructions in one world and score each turn independently."""
import argparse
import json
import os
import shutil
from pathlib import Path

from household.public_outcome import COMPLETED_STATES
from household.skill_store import SkillStore, student_versions
from household.skill_validation import physical_checks
from scripts.agent_loop import checkpoint
from scripts.mission import start_world, stop_world
from scripts.session import run_turn

LOGS = ("agent.jsonl", "evaluator.jsonl", "shirt-physics.jsonl", "slam.log")


def score_window(data, ep, offsets, folder, contract):
    folder.mkdir()
    for name in LOGS:
        source = ep / name
        if not source.exists():
            continue
        with source.open("rb") as src, (folder / name).open("wb") as dst:
            src.seek(offsets.get(name, 0))
            shutil.copyfileobj(src, dst)
    evaluator = folder / "evaluator.jsonl"
    if not evaluator.exists() or not evaluator.stat().st_size:
        return {contract: False}
    return physical_checks(data, folder, contract)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    spec = json.loads(args.suite.read_text())
    data = Path(os.environ["HOUSE_DATA"])
    env = dict(os.environ, HOUSE_SCENARIO=spec["scenario"], HOUSE_SCENE_SEED=str(args.seed))
    ep = start_world(data, env, spec["spawn"])
    report = {"seed": args.seed, "episode": ep.name, "turns": [], "passed": False}
    checkpoint(ep / "sequence.json", report)
    try:
        prior = []
        for index, item in enumerate(spec["instructions"]):
            offsets = {n:(ep / n).stat().st_size for n in LOGS if (ep / n).exists()}
            session, state = run_turn(data, env, item["request"], args.device, prior)
            checks = score_window(data, ep, offsets, ep / f"turn-{index+1}", item["contract"])
            passed = state["state"] in COMPLETED_STATES and bool(checks) and all(checks.values())
            versions = student_versions(state["decisions"])
            if versions:
                store = SkillStore(data)
                for digest, executed in versions.items():
                    store.record_use(state["runtime"], digest, f"{ep.name}/turn-{index+1}", passed and executed)
            report["turns"].append(dict(request=item["request"], session=session, state=state["state"],
                                        versions=versions, checks=checks, passed=passed))
            checkpoint(ep / "sequence.json", report)
            if state["state"] in ("awaiting_confirmation", "awaiting_validation"):
                break
        report["passed"] = len(report["turns"]) == len(spec["instructions"]) and all(t["passed"] for t in report["turns"])
        checkpoint(ep / "sequence.json", report)
        print(json.dumps(report), flush=True)
    finally:
        stop_world(data, env, ep)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
