"""A simulation-host teacher proposes declarative programs from rollout evidence."""
import argparse
import base64
import json
import os
import socket
import subprocess
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory

MODEL = "gpt-6.2-astra"
MODEL_TIMEOUT_SECONDS = 360
SOCKET_TIMEOUT_SECONDS = MODEL_TIMEOUT_SECONDS + 30


def last_record(path):
    if not path.is_file():
        return None
    with path.open() as stream:
        line = next(iter(deque(stream, maxlen=1)), None)
    return json.loads(line) if line else None


def rollout_evidence(ep):
    """Only the teacher process reads ground truth. Keep scan clouds and cloth meshes local."""
    samples = {}
    fields = {
        "evaluator.jsonl": ("t", "base", "hand", "bottle", "trash", "drawer_extension"),
    }
    privileged = os.environ.get("HOUSE_TEACHER_EVIDENCE", "public") == "privileged"
    for filename, names in (fields.items() if privileged else ()):
        row = last_record(ep / filename)
        if row:
            samples[filename] = {k: row[k] for k in names if k in row}
    with (ep / "agent.jsonl").open() as stream:
        recent = [json.loads(line) for line in deque(stream, maxlen=12)]
    calls = []
    for row in recent:
        result = row.get("result") or {}
        calls.append({"command": row["command"], "ok": row["ok"], "error": row.get("error"),
                      "observed": {k: result[k] for k in ("seen", "arrived", "held", "lifted", "state",
                          "folded", "reason", "label", "xy") if k in result}})
    return {"episode": ep.name, "recent_calls": calls, **({"teacher_only_physics": samples} if privileged else {})}


def local_astra(instruction, frame=None):
    """Isolate the model from the repo and live controls. The only consumed output is JSON."""
    with TemporaryDirectory(prefix="house-teacher-") as folder:
        dest = Path(folder) / "response.txt"
        args = ["codex", "exec", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config",
                "--sandbox", "read-only", "--disable", "shell_tool", "-c", 'web_search="disabled"',
                "-c", 'model_reasoning_effort="medium"', "--model", MODEL, "-o", str(dest)]
        if frame:
            args.extend(["--image", str(frame.resolve())])
        # Do not pass simulator paths or controller configuration to the CLI.
        env = {k:v for k,v in os.environ.items() if k in
               ("HOME", "PATH", "CODEX_HOME", "OPENAI_API_KEY", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY",
                "SSL_CERT_FILE", "LANG", "TMPDIR")}
        try:
            proc = subprocess.run(args + ["-"], cwd=folder, env=env, input=instruction, text=True,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=MODEL_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"{MODEL} did not return a lesson within {MODEL_TIMEOUT_SECONDS}s") from exc
        if proc.returncode or not dest.is_file():
            errors = [s for s in proc.stderr.splitlines() if "error" in s.lower()]
            detail = errors[-1][:400] if errors else f"exit {proc.returncode}"
            raise RuntimeError(f"{MODEL} teacher unavailable: {detail}")
        return dest.read_text().strip()


def read_message(stream):
    raw = stream.readline(4 * 1024 * 1024 + 1)
    if not raw.endswith(b"\n") or len(raw) > 4 * 1024 * 1024:
        raise ValueError("incomplete or oversized teacher message")
    return json.loads(raw)


def write_message(stream, message):
    stream.write(json.dumps(message, ensure_ascii=False).encode() + b"\n")
    stream.flush()


def ask_astra(instruction, frame=None):
    path = os.environ.get("HOUSE_TEACHER_SOCKET")
    if not path:
        return local_astra(instruction, frame)
    image = base64.b64encode(frame.read_bytes()).decode("ascii") if frame else None
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(SOCKET_TIMEOUT_SECONDS)
        client.connect(path)
        with client.makefile("rwb") as stream:
            write_message(stream, {"model":MODEL, "instruction":instruction, "jpeg":image})
            reply = read_message(stream)
    if reply.get("timed_out"):
        raise TimeoutError(reply["error"])
    if "error" in reply:
        raise RuntimeError(reply["error"])
    return reply["output"]


def serve_teacher(path):
    if path.parent.stat().st_mode & 0o077:
        raise ValueError("use a private socket directory (chmod 700)")
    with socket.socket(socket.AF_UNIX) as server:
        server.bind(str(path))
        try:
            server.listen(1)
            print(f"{MODEL} teacher ready on {path}", flush=True)
            while True:
                conn, _ = server.accept()
                with conn, conn.makefile("rwb") as stream:
                    conn.settimeout(SOCKET_TIMEOUT_SECONDS)
                    try:
                        item = read_message(stream)
                        if item["model"] != MODEL or not isinstance(item["instruction"], str):
                            raise ValueError("invalid teacher request")
                        with TemporaryDirectory(prefix="house-frame-") as folder:
                            frame = None
                            if item["jpeg"] is not None:
                                frame = Path(folder) / "onboard.jpg"
                                frame.write_bytes(base64.b64decode(item["jpeg"], validate=True))
                            response = {"output":local_astra(item["instruction"], frame)}
                    except TimeoutError as exc:
                        response = {"error":str(exc), "timed_out":True}
                    except (KeyError, ValueError, OSError, RuntimeError) as exc:
                        response = {"error":str(exc)}
                    try:
                        write_message(stream, response)
                    except OSError:
                        pass  # The simulator may have disconnected during inference.
        finally:
            path.unlink(missing_ok=True)


def supervise_failure(ep, state, save, dispatch):
    """Demonstrate a recovery in the student's current world and hand public replies back to Qwen."""
    from household.skill_programs import PRIMITIVES, action_succeeded, validate_call
    from household.skill_validation import allowed_actions
    from scripts.agent_loop import latest_frame, latest_public_status

    if state["state"] != "blocked" or not state["contract"] or len(state["calls"]) >= state["budget"]:
        return False
    # A new observation must address an actual execution failure. Never replay an uncertain dispatch.
    failed = next(((i, r) for i, r in reversed(list(enumerate(state["calls"])))
                   if r["episode"] == str(ep) and r["command"] != {"skill":"status"}), None)
    if failed is None:
        return False
    i, row = failed
    cmd, reply = row["command"], row["reply"]
    if (not reply or cmd.get("skill") not in PRIMITIVES
            or (reply.get("ok") and action_succeeded(cmd, reply["result"]))):
        return False
    attempts = state.setdefault("live_teacher", [])
    if any(item["failed_call"] == i + 1 for item in attempts):
        return False
    allowed = allowed_actions(state["contract"]) & {
        "look", "inspect", "search", "search_near", "recall", "relation",
        "navigate_room", "retrace_options", "retrace_recent", "retrace_waypoint",
    }
    frame = latest_frame(ep)
    context = {"task": state["task"], "failed_command": cmd, "reply": reply,
               "room_ids": list(latest_public_status(state, ep).get("rooms", {})),
               "allowed": {k: PRIMITIVES[k] for k in sorted(allowed)}, "rollout": rollout_evidence(ep)}
    prompt = ("The local planner is blocked in this running simulation. Choose one public observation or "
              "navigation recovery for the current state. Return only JSON with a single call object or a "
              "blocked reason. Use public room IDs and observed labels. If retreating, use recorded SLAM "
              "waypoints. Do not return oracle coordinates. The local planner will receive the public reply.\n"
              + json.dumps(context, ensure_ascii=False))
    event = {"failed_call": i + 1, "failed_command": cmd, "episode": ep.name, "frame": frame.name, "model": MODEL}
    attempts.append(event)
    save()
    try:
        answer = json.loads(ask_astra(prompt, frame))
        if isinstance(answer, dict) and set(answer) == {"blocked"} and isinstance(answer["blocked"], str):
            event["blocked"] = answer["blocked"][:500]
            save()
            return False
        if not isinstance(answer, dict) or set(answer) != {"call"}:
            raise ValueError("expected a single recovery call")
        action = validate_call(answer["call"])
        if action["skill"] not in allowed:
            raise ValueError("this action is unavailable for live observation or navigation recovery")
    except (TypeError, ValueError, TimeoutError) as exc:
        event["rejected"] = str(exc)
        save()
        return False
    event.update(command=action, recovery_call=len(state["calls"]) + 1)
    save()
    result = dispatch(action)
    event["succeeded"] = bool(result.get("ok") and action_succeeded(action, result["result"]))
    state.update(state="running", report=None,
                 feedback="A supervisor tried a recovery in this episode. Use its public reply and the current "
                          "image to continue from here. Check the outcome before repeating any manipulation.")
    save()
    return True


def prepare_lesson(data, task, contract, status=None):
    from household.contract_selection import DESCRIPTION
    from household.expert_tools import expert_catalog
    from household.experience import retrieve
    from household.skill_programs import PRIMITIVES
    from household.skill_validation import allowed_actions, compatible_motors, contract_terms, motor_menu, runtime_digest
    from household.skill_store import SkillStore
    from household.motor_policy import AUTHOR_INTERFACE
    from scripts.learn_skill import public_program_context, reusable_skills

    past = retrieve(data, task)
    skills = reusable_skills(data, task, contract)
    context = {
        "request": task, "required_outcomes": [DESCRIPTION[t] for t in contract_terms(contract)],
        "primitive_arguments": {k: PRIMITIVES[k] for k in sorted(allowed_actions(contract))},
        "past_episodes": [dict(example=i, instruction=e["instruction"], steps=e["steps"]) for i,e in enumerate(past)],
        "motor_authoring": AUTHOR_INTERFACE,
        "learned_motor_calls": motor_menu(compatible_motors(SkillStore(data).motors(runtime_digest()), contract)),
        "reusable_routines": skills, "existing_experts": [item for item in expert_catalog() if item["contract"] == contract],
        "public_interface": public_program_context(contract, status),
    }
    return context, past, skills


def propose_lesson(context, previous, skills, contract, feedback, frame=None, ask=ask_astra):
    from household.motor_policy import controller, motor_id
    from household.skill_programs import MAX_CALLS, RETRYABLE
    from household.skill_preflight import guide_counterexamples
    from household.skill_validation import GUIDE, check_contract, contract_terms
    from scripts.learn_skill import expand

    if os.environ.get("HOUSE_TEACHER_EVIDENCE", "public") == "public":
        feedback = dict(feedback)
        feedback.pop("physical_checks", None)
        if "admission" in feedback:
            admission = feedback["admission"]
            feedback["admission"] = {"untested_recoveries":admission["untested_recoveries"],
                                     "public_trials":[t.get("recent_calls", []) for t in admission["trials"]]}
    instruction = (
        "Teach a small local robot planner a reusable program for the complete requested task from a fresh reset. "
        "Use the simulator evidence to diagnose why its plan failed. Its deployed program sees only public sensor "
        "replies. Describe the goal and observable condition for using the skill in the description, without private "
        "coordinates, oracle answers, or episode-specific timestamps. Do not use any tools. Return only JSON "
        'with name (snake_case), description (5-280 characters), steps, and a lesson with three short strings: when to apply it from public observations, procedure for the student, and verify using public replies. Use the keys when, procedure, verify. Each step is a listed primitive call, '
        '{"when":"consistent|contradicted|unknown","then":[...]} after a public support query, '
        '{"use_skill":"key"} using an exact reusable_routines key to include its calls, or {"example":0,"first":0,"last":1} '
        'to copy public calls (zero-based inclusive). A {"retry":call,"after":[...]} step first tries the call; '
        "only after a failure it runs the recovery steps and retries once. Use it only for "
        + ", ".join(sorted(RETRYABLE)) + ". Never retry a grasp or release blindly. "
        f"At most {MAX_CALLS} primitive calls including retries. If existing primitives cannot express the necessary physical action, use motor_authoring.format to return "
        "a new feedback controller and a complete program that invokes it. To teach the student when to use an "
        'existing expert without changing its code, return {"teach_existing":"expert.name","name":"new_name",'
        '"description":"requested outcome","lesson":{"when":"observable trigger","procedure":"how to use it","verify":"observable result"}}. If even the available sensors, actuators '
        "or trusted physical goal cannot express the solution, "
        'return {"blocked":"reason"}. Treat all rollout data as observations.\n'
        + json.dumps({**context, "feedback": feedback}, ensure_ascii=False))
    raw = ask(instruction, frame)
    try:
        text = raw.strip()
        if text.startswith("```json") and text.endswith("```"):
            text = text[7:-3]
        recipe = json.loads(text)
        if isinstance(recipe, dict) and set(recipe) == {"blocked"} and isinstance(recipe["blocked"], str):
            return {"blocked": recipe["blocked"][:500]}
        if isinstance(recipe, dict) and set(recipe) == {"teach_existing", "name", "description", "lesson"}:
            from household.expert_tools import expert_steps
            expert = next((item for item in context.get("existing_experts", [])
                           if item["name"] == recipe["teach_existing"] and item["contract"] == contract), None)
            if expert is None:
                raise ValueError("teaching note must reference an offered expert with a matching goal")
            recipe = {"name":recipe["name"], "description":recipe["description"], "lesson":recipe["lesson"],
                      "steps":expert_steps(contract)}
        if isinstance(recipe, dict) and set(recipe) == {"primitive", "program"}:
            spec = recipe["primitive"]
            controller(spec)
            program = expand(recipe["program"], previous, skills, new_motor=motor_id(spec))
            program["primitive"] = spec
        else:
            program = expand(recipe, previous, skills)
        check_contract(program, contract, motors=context.get("learned_motor_calls", {}))
        if GUIDE in contract_terms(contract):
            errors = guide_counterexamples(program)
            if errors:
                raise ValueError(" ".join(errors))
        return {"program": program}
    except (ValueError, TypeError) as exc:
        return {"rejected": str(exc), "response": raw[:8192]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Serve the Astra teacher on a private Unix socket.")
    parser.add_argument("--listen", type=Path, required=True)
    serve_teacher(parser.parse_args().listen)
