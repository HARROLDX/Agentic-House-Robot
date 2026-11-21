"""Practice a household instruction on fresh seeds with Qwen and a simulation teacher."""
import argparse
import json
import os
from pathlib import Path
import secrets
from time import time_ns

from household.experience import remember
from household.public_outcome import COMPLETED_STATES
from household.skill_store import SkillStore, student_versions
from household.skill_paths import library_dir
from household.skill_programs import fingerprint, validate_call, action_succeeded
from household.skill_queue import read_draft, stage
from household.skill_validation import CONTRACTS, ROOT, contract_terms, physical_checks, sandbox, task_start
from scripts.agent_loop import checkpoint, latest_frame, latest_public_status
from scripts.mission import run_agent, start_world, stop_world
from scripts.simulation_teacher import MODEL, prepare_lesson, propose_lesson, rollout_evidence


def student_episode(data, task, contract, env, spawn, device, live_rounds):
    ep = start_world(data, env, spawn)
    preserve = False
    try:
        args = ["--task", task, "--device", device, "--live-teacher-rounds", str(live_rounds)]
        if contract:
            args += ["--contract", contract]
        student_env = dict(env)
        if not live_rounds:
            student_env.pop("HOUSE_TEACHER_SOCKET", None)
            student_env.pop("HOUSE_TEACHER_EVIDENCE", None)
        session, state = run_agent(data, student_env, args)
        if Path(state["episode"]) != ep:
            raise RuntimeError("planner ran in a different episode")
        preserve = state["state"] == "awaiting_confirmation"
    finally:
        if not preserve:
            stop_world(data, env, ep)
    return ep, session, state


def remember_success(data, task, calls):
    # Store clean, physically successful paths as examples. A partial failed manipulation
    # must not be silently copied as an unconditional procedure for a fresh start.
    steps = []
    for row in calls:
        cmd, reply = row["command"], row["reply"]
        if cmd == {"skill": "status"} or "locate" in cmd or "verify_desk" in cmd:
            continue
        try:
            validate_call(cmd)
        except ValueError:
            return None
        if not reply.get("ok") or not action_succeeded(cmd, reply["result"]):
            return None
        steps.append(cmd)
    return remember(data, task, steps) if steps else None


def admission_feedback(data, receipt):
    trials = []
    for trial in receipt["trials"]:
        info = {k:trial[k] for k in ("episode", "scenario", "passed", "execution_ok", "checks")}
        if not trial["passed"]:
            info.update(rollout_evidence(data / "runs" / trial["episode"]))
        trials.append(info)
    return {"trials": trials, "untested_recoveries": receipt["untested_recoveries"]}


def practice(data, task, contract, env, spawn, device, rounds, record, save, student_attempts=2):
    """Validate Qwen first. Re-enter ordinary local routing after each admitted repair."""
    report = record["events"]
    lessons = 0
    tried = set()
    failures = 0
    env = dict(env)
    tested_drafts = set()
    admitted_digest = None
    while True:
        # Only the student acts in this episode. Teacher proposals run on separate admission seeds.
        ep, session, state = student_episode(data, task, contract, env, spawn, device, 0)
        demonstrations = state.get("live_teacher", [])
        lessons += len(demonstrations)
        event = {"source":"qwen", "session":session, "episode":ep.name, "state":state["state"]}
        if demonstrations:
            event["live_teacher"] = demonstrations
        report.append(event)
        save()
        if state["state"] == "awaiting_confirmation":
            return "awaiting_confirmation"
        contract = state["contract"]
        versions = student_versions(state["decisions"])
        event["invoked_versions"] = list(versions)
        event["completed_versions"] = [key for key, ok in versions.items() if ok]
        if not contract:
            return "no_bound_physical_test"
        event["contract"] = contract
        if state["state"] in COMPLETED_STATES:
            checks = physical_checks(data, ep, contract)
            event["physical_checks"] = checks
        passed = (bool(event.get("physical_checks")) and all(event["physical_checks"].values()) and not demonstrations)
        for digest, executed in versions.items():
            SkillStore(data).record_use(state["runtime"], digest, ep.name, passed and executed)
        if passed and admitted_digest and not versions.get(admitted_digest):
            return "completed_with_alternative_skill"
        if passed:
            event["experience_id"] = remember_success(data, task, state["calls"])
            return "passed"
        failures += 1
        public = rollout_evidence(ep)
        if failures < student_attempts and state["state"] != "awaiting_validation":
            env["HOUSE_PREVIOUS_ATTEMPT"] = json.dumps({"report": state["report"], "recent_calls": public["recent_calls"]})
            event["next"] = "student_revision"
            save()
            continue
        feedback = {"local_state": state["state"], "local_report": state["report"],
                    "physical_checks": event.get("physical_checks"), "rollout": public,
                    "local_synthesis": [d["synthesis_attempts"] for d in state["decisions"] if "synthesis_attempts" in d],
                    "last_decision": state["decisions"][-1].get("model_output") if state["decisions"] else None}
        if demonstrations:
            feedback["live_demonstrations"] = demonstrations
        candidate = None
        if (state["state"] == "awaiting_validation" and failures <= student_attempts
                and state["pending"]["id"] not in tested_drafts):
            tested_drafts.add(state["pending"]["id"])
            item = read_draft(data, state["pending"]["id"])
            if item["contract"] != contract:
                raise RuntimeError("staged draft differs from the mission contract")
            candidate = item["program"]
        lesson = None
        while True:
            if candidate is not None:
                digest = fingerprint(candidate)
                if digest in tried:
                    feedback["rejection"] = "This program was already tested in this mission; change the repair."
                else:
                    tried.add(digest)
                    draft = stage(data, candidate, contract)
                    attempt = {"source":"admission", "draft":draft, "proposed_by": MODEL if lesson else "qwen"}
                    report.append(attempt)
                    save()
                    receipt = sandbox(data, candidate, contract)
                    attempt["receipt"] = receipt
                    save()
                    if receipt["registered"]:
                        admitted_digest = digest
                        env.pop("HOUSE_PREVIOUS_ATTEMPT", None)
                        if lesson is not None:
                            failures = 0
                        break
                    feedback["failed_candidate"] = candidate
                    feedback["admission"] = admission_feedback(data, receipt)
            if failures < student_attempts:
                env["HOUSE_PREVIOUS_ATTEMPT"] = json.dumps({"report":state["report"], "recent_calls":public["recent_calls"],
                                                            "failed_candidate":candidate, "revision":feedback.get("rejection"),
                                                            "public_trials":[t.get("recent_calls", []) for t in feedback.get("admission", {}).get("trials", [])]})
                break
            if lessons >= rounds:
                return "repair_budget_exhausted"
            if lesson is None:
                lesson = prepare_lesson(data, task, contract, latest_public_status(state, ep))
            lessons += 1
            context, past, skills = lesson
            try:
                answer = propose_lesson(context, past, skills, contract, feedback, latest_frame(ep))
            except TimeoutError as exc:
                report.append({"source":MODEL, "round":lessons, "transport_error":str(exc)})
                save()
                candidate = None
                if lessons == rounds:
                    return "teacher_timeout"
                continue
            report.append({"source":MODEL, "round":lessons, "feedback":feedback.copy(), **answer})
            save()
            if "blocked" in answer:
                return "teacher_blocked"
            candidate = answer.get("program")
            if candidate is None:
                feedback["last_rejection"] = answer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True)
    p.add_argument("--contract", help="optional whole-instruction physical test")
    p.add_argument("--student-attempts", type=int, default=2)
    p.add_argument("--teacher-evidence", choices=("public","privileged"), default="public")
    p.add_argument("--episodes", type=int, default=1, help="number of fresh practice seeds")
    p.add_argument("--seed", type=int, help="repeat the student start for a single practice episode")
    p.add_argument("--teacher-rounds", type=int, default=2, help="maximum Astra requests per seed")
    p.add_argument("--scenario", choices=("standard", "desk", "floor", "shirt"))
    p.add_argument("--spawn", nargs=3, type=float)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    os.environ["HOUSE_TEACHER_EVIDENCE"] = args.teacher_evidence
    if args.student_attempts < 1 or args.episodes < 1 or args.teacher_rounds < 0:
        p.error("episodes must be positive and teacher-rounds nonnegative")
    if args.seed is not None and (args.episodes != 1 or not 0 <= args.seed < 2**31):
        p.error("--seed requires a single episode and a nonnegative 31-bit seed")
    if os.environ.get("HOUSE_SCENE_FILE"):
        p.error("this custom USD has no independent physics evaluator for admission")
    try:
        terms = contract_terms(args.contract) if args.contract else []
    except ValueError as err:
        p.error(str(err))
    start_task = next((t for t in terms if "desk" in CONTRACTS[t]), next(iter(terms), None))
    data = Path(os.environ["HOUSE_DATA"]).resolve()
    path = library_dir(data) / "practice" / (str(time_ns()) + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    run = {"task":args.task, "teacher":MODEL, "teacher_evidence":args.teacher_evidence, "student_attempts":args.student_attempts, "teacher_rounds_per_seed":args.teacher_rounds, "seeds":[]}
    print(json.dumps({"practice_log":str(path)}), flush=True)
    for i in range(args.episodes):
        seed = secrets.randbelow(2**31-1) if args.seed is None else args.seed
        scenarios = CONTRACTS[start_task] if start_task else ("standard",)
        scenario = args.scenario or scenarios[i % len(scenarios)]
        spawn = args.spawn or task_start(start_task, seed, i)
        env = dict(os.environ, HOUSE_DATA=str(data), HOUSE_SCENE_SEED=str(seed),
                   HOUSE_SCENARIO=scenario, PYTHONPATH=os.pathsep.join(filter(None, (str(ROOT), os.environ.get("HOUSE_PLANNER_DEPS")))))
        record = {"seed":seed, "scenario":scenario, "spawn":spawn, "events":[], "result":"running"}
        run["seeds"].append(record)
        checkpoint(path, run)
        try:
            record["result"] = practice(data, args.task, args.contract, env, spawn, args.device, args.teacher_rounds,
                                        record, lambda: checkpoint(path, run), student_attempts=args.student_attempts)
        except Exception as exc:
            record.update(result="interrupted", error=str(exc))
            raise
        finally:
            checkpoint(path, run)
        print(json.dumps({"seed":seed, "result":record["result"]}), flush=True)
        if record["result"] in ("awaiting_confirmation", "no_bound_physical_test"):
            break
    return 0 if all(r["result"] == "passed" for r in run["seeds"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
