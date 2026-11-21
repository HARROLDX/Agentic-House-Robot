"""Compose bounded skills from recorded experience and promote them after physical tests."""
import argparse
import json
import os
import re
from pathlib import Path

from household.experience import retrieve, words
from household.expert_tools import EXPERTS, SKILL_BEHAVIOR, expert_steps
from household.skill_paths import library_dir
from household.skill_programs import PRIMITIVES, fingerprint
from household.skill_store import SkillStore
from household.skill_queue import read_draft, stage
from household.skill_preflight import compose_from_examples, guide_counterexamples
from household.skill_validation import CONTRACT_TEXT, GUIDE, allowed_actions, check_contract, compatible_motors, contract_terms, motor_menu, runtime_digest, sandbox
from scripts.agent_loop import QwenPlanner


def reusable_skills(data, task, contract):
    store = SkillStore(data)
    runtime = runtime_digest()
    query = words(task)
    skills = store.catalog(runtime)
    skills.sort(key=lambda s: len(query & words(s["description"] + " " + s["name"])), reverse=True)
    result = {}
    for item in skills:
        if item["digest"] in result:
            continue
        program = store.resolve(item["name"], runtime, item["digest"])
        try:
            check_contract(program, contract, data=data)
        except ValueError:
            continue
        result[item["digest"]] = program
        if len(result) == 3:
            break
    terms = contract_terms(contract)
    if len(terms) > 1:
        for term in terms:
            if term in EXPERTS:
                name = "builtin_" + term.replace("-", "_")
                program = {"name": name, "description": EXPERTS[term], "steps": expert_steps(term)}
                check_contract(program, contract, data=data)
                result[name] = program
    return result


def expand(recipe, examples, skills=None, new_motor=None):
    """Inline selected slices of public experience; the result passes the ordinary compiler."""
    if not isinstance(recipe, dict) or set(recipe) - {"lesson"} != {"name", "description", "steps"}:
        raise ValueError("expected name, description and steps")
    def unpack(steps, depth=0):
        if not isinstance(steps, list) or not 1 <= len(steps) <= 24 or depth > 2:
            raise ValueError("invalid recipe length or depth")
        compiled = []
        for s in steps:
            if isinstance(s, dict) and set(s) == {"example", "first", "last"}:
                e, a, b = (s[k] for k in ("example", "first", "last"))
                if (any(type(x) is not int for x in (e, a, b)) or not 0 <= e < len(examples)
                        or not 0 <= a <= b < len(examples[e]["steps"])):
                    raise ValueError("invalid experience slice")
                compiled.extend(examples[e]["steps"][a:b+1])
            elif new_motor and s == {"skill":"new_motor"}:
                compiled.append({"skill":new_motor})
            elif isinstance(s, dict) and set(s) == {"use_skill"}:
                key = s["use_skill"]
                if not isinstance(key, str) or key not in (skills or {}):
                    raise ValueError("unknown validated skill digest")
                compiled.extend(skills[key]["steps"])
            elif isinstance(s, dict) and set(s) == {"retry", "after"}:
                compiled.append({"retry": s["retry"], "after": unpack(s["after"], depth+1)})
            elif isinstance(s, dict) and set(s) == {"when", "then"}:
                compiled.append({"when": s["when"], "then": unpack(s["then"], depth+1)})
            else:
                compiled.append(s)
        return compiled
    return {**recipe, "steps": unpack(recipe["steps"])}


def public_program_context(contract, status=None):
    """Give both authors the same public names and the host's observable test requirements."""
    from household.navigation import ROOMS
    from household.skill_validation import contract_terms

    context = {"validation_room_ids": list(ROOMS),
               "current_room_ids": list((status or {}).get("rooms", {})),
               "memory_api": "search/inspect take an unqualified label; observations also create room/label keys. "
                             "Use that key to revisit a particular instance. watch([]) turns off passive "
                             "updates. relation(subject, 'on', reference) reads the recorded evidence."}
    context["skill_behavior"] = {k: v for k, v in SKILL_BEHAVIOR.items() if k in allowed_actions(contract)}
    if GUIDE in contract_terms(contract):
        context["test_requirements"] = (
            "Both fresh admission starts are in the bedroom. The living-room report must use bottle and "
            "bedroom/desk sightings acquired before departure, with passive updates disabled. The contract "
            "checks the first relation(bottle, on, bedroom/desk). On consistent, return to the bedroom and "
            "confirm the remembered desk by docking to bedroom/desk. On contradicted, stay in the living room "
            "without navigating or docking. The controller uses room id living. The test observes both starts.")
    return context


def synthesize(data, task, contract, image, model, status=None):
    previous = retrieve(data, task)
    examples = [{"example": i, "past_request": item["instruction"],
                 "steps": dict(enumerate(item["steps"]))} for i, item in enumerate(previous)]
    skills = reusable_skills(data, task, contract)
    motors = compatible_motors(SkillStore(data).motors(runtime_digest()), contract)
    fields = {name: PRIMITIVES[name] for name in sorted(allowed_actions(contract))}
    if len(contract_terms(contract)) > 1 and skills:
        composition = ("For this combined outcome, prefer composing the offered routines with use_skill "
                       "steps. Use their exact keys. State their order in the steps array. The host will "
                       "expand and independently test the complete program. ")
    else:
        composition = ""
    instruction = (
        'Write one small reusable robot program. Return one JSON object with name, description, steps, and '
        'a lesson object {"when":"observable trigger","procedure":"how to execute or adapt","verify":"public success evidence"}. '
        'For a sequential request list literal calls in execution order. Only branch when the request is conditional. '

        "The trusted tester supplies the contract; do not return a contract. Reuse portions of successful past "
        "programs. To copy calls first through last inclusive from a numbered example, write "
        '{"example":0,"first":1,"last":2}. To branch on the last support measurement, write '
        '{"when":"consistent","then":[...]}. States: consistent=on the desk, contradicted=off, unknown=unseen. '
        'Use {"retry":call,"after":[...]} to recover from a failed observation or navigation and retry it once. '
        'A literal primitive such as {"skill":"settle"} is also legal. Prefer copying matching successful experience slices over restating each call. Choose a short snake_case name and describe '
        'the requested task. Preserve early observations needed after a room change. In a conditional task, '
        'execute the shared prefix first, and include only the remaining motion under the correct branch.\n'
        + composition
        + ('Use {"use_skill":"KEY"} with an actual key from offered_routines. ' if skills else '')
        + json.dumps({"request":task, "physical_goal":CONTRACT_TEXT.get(contract,contract),
                      "examples":examples, "allowed":fields, "learned_motor_calls":motor_menu(motors), "public_interface":public_program_context(contract, status),
                      "offered_routines":{k:{"description":v["description"], "lesson":v.get("lesson")} for k,v in skills.items()}},ensure_ascii=False))
    attempts = []
    for _ in range(2):
        raw = model.choose(instruction, image, 384)
        attempt = {"raw": raw}
        attempts.append(attempt)
        try:
            fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw.strip(), re.DOTALL)
            recipe = json.loads(fenced.group(1) if fenced else raw)
            program = expand(recipe, previous, skills)
            check_contract(program, contract, motors=motors)
            if contract == GUIDE:
                counterexamples = guide_counterexamples(program)
                if counterexamples:
                    raise ValueError(" ".join(counterexamples))
            return program, previous, attempts
        except (ValueError, TypeError) as exc:
            attempt["rejected"] = str(exc)
            instruction += ("\nYour previous draft was rejected: " + str(exc) + ". Here is the rejected draft: "
                            + raw[:1800] + '\nReturn corrected JSON. Each lesson is an object with string fields '
                            'when, procedure and verify. An unconditional sequence uses a plain list of steps.')
    if contract == GUIDE and previous:
        def test(program):
            try:
                check_contract(program, contract, motors=motors)
            except ValueError as exc:
                return [str(exc)]
            return guide_counterexamples(program)
        name = "composed_" + fingerprint({"task":task})[:12]
        program, details = compose_from_examples(previous, test, name, task)
        attempts.append(details)
        if program is not None:
            return program, previous, attempts
    return None, previous, attempts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--task"); group.add_argument("--draft")
    p.add_argument("--contract")
    p.add_argument("--image", type=Path, help="public RGB for synthesis only")
    p.add_argument("--draft-only", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--reuse", action="store_true", help="exercise the registered skill on a third fresh reset")
    args = p.parse_args()
    data = Path(os.environ["HOUSE_DATA"])
    if args.task:
        if not args.contract or not args.image:
            p.error("provide a physical --contract and a public RGB --image when synthesizing")
        model = QwenPlanner(data / "models/Qwen3-VL-8B-Instruct", args.device)
        program, previous, attempts = synthesize(data, args.task, args.contract, args.image, model)
        from time import time_ns
        root = library_dir(data) / "proposals"
        root.mkdir(exist_ok=True)
        draft = stage(data, program, args.contract) if program else "rejected-" + str(time_ns())
        (root / (draft + ".json")).write_text(json.dumps(dict(task=args.task, contract=args.contract,
            image=args.image.name, experience_ids=[r["experience_id"] for r in previous], attempts=attempts,
            program=program), indent=2))
        if program is None:
            raise ValueError(f"no valid program; see proposal {draft}")
    else:
        draft = args.draft
    print(json.dumps({"draft": draft}), flush=True)
    if args.draft_only:
        return 0
    item = read_draft(data, draft)
    result = sandbox(data, item["program"], item["contract"])
    print(json.dumps(result), flush=True)
    if result["registered"] and args.reuse:
        result = sandbox(data, item["program"], item["contract"], reuse=True)
        print(json.dumps({"reuse": result}), flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
