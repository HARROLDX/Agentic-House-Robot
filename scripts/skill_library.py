"""Stage, verify, discover and invoke observation-dependent generated skills."""
import argparse
import json
import os
from pathlib import Path

from household.skill_programs import PRIMITIVES, run_program
from household.skill_queue import read_draft, stage
from household.skill_store import SkillStore
from household.skill_validation import CONTRACTS, motor_menu, runtime_digest, sandbox
from scripts.replay import call


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("catalog")
    sub.add_parser("handbook")
    draft = sub.add_parser("draft")
    draft.add_argument("source", type=Path)
    draft.add_argument("--contract", required=True, help="a supported task or all:<task>+<task>")
    for mode in ("validate", "retest"):
        cmd = sub.add_parser(mode)
        cmd.add_argument("draft")
    use = sub.add_parser("invoke")
    use.add_argument("name")
    use.add_argument("--digest")
    args = p.parse_args()
    data = Path(os.environ["HOUSE_DATA"]).resolve()
    if args.action == "handbook":
        print(json.dumps(SkillStore(data).handbook(runtime_digest()), ensure_ascii=False, indent=2))
        return 0
    if args.action == "catalog":
        store = SkillStore(data)
        runtime = runtime_digest()
        result = {"primitives": PRIMITIVES, "learned_motors": motor_menu(store.motors(runtime)), "learned": store.catalog(runtime),
                  "testable_contracts": list(CONTRACTS)}
    elif args.action == "draft":
        result = {"draft": stage(data, json.loads(args.source.read_text()), args.contract)}
    elif args.action in ("validate", "retest"):
        item = read_draft(data, args.draft)
        result = sandbox(data, item["program"], item["contract"], reuse=args.action == "retest")
    else:
        program = SkillStore(data).resolve(args.name, runtime_digest(), args.digest)
        episode = Path((data / "active-run").read_text().strip())
        result = run_program(program, lambda step: call(episode, step))
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0 if result.get("ok", result.get("passed", True)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
