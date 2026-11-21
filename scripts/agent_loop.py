"""Run an observation-conditioned household agent against the public skill socket."""
import argparse
import fcntl
import hashlib
import json
import os
import re
import uuid
from contextlib import contextmanager
from pathlib import Path

from household.contract_selection import ContractReviewer, infer_contract
from household.experience import retrieve
from household.retrieval_request import (clarification, confirmation_matches, confirmed_retrieval_steps,
                                         needs_location, retrieval_request)
from household.public_outcome import COMPLETED_STATES, bedroom_fold_observed, finished_desk_task, manipulation_outcome, missing_transfer, registered_outcome
from household.expert_tools import SKILL_BEHAVIOR, ExpertRouter, execute_expert, expert_catalog, expert_steps, shortlist_skills
from household.skill_programs import MAX_CALLS, PRIMITIVES, fingerprint, program_calls, run_program, valid_value, validate_call
from household.skill_queue import stage
from household.skill_store import SkillStore
from household.skill_validation import CONTRACTS, CONTRACT_TEXT, allowed_actions, check_contract, compatible_motors, contract_terms, motor_menu, runtime_digest
from household.wire import connect, receive, send

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("HOUSE_DATA", "/media/msc-auto/HDD/Harroldx/household_moma"))
FRAME = re.compile(r"view-([0-9]+)\.jpg\Z")
SESSION = re.compile(r"[0-9a-f]{32}\Z")
ACTION = {"call", "use", "verify_desk", "locate", "propose", "done", "blocked"}


def contracts():
    descriptions = {r["id"]: r["instruction"] for r in json.loads((ROOT / "tasks/household.json").read_text())}
    return {k: CONTRACT_TEXT.get(k, descriptions.get(k, k)) for k in CONTRACTS}


def prompt(task, history, available, remaining, pending, contract=None, examples=(), reconsider=False, motors=None, prior_turns=()):
    # Keep the current state and recent feedback in the prompt. Full history
    # remains in the session log and earlier sightings are accessible via recall.
    latest = next((h for h in reversed(history) if h["command"] == {"skill":"status"}), None)
    recent = [h for h in history if h["command"] != {"skill":"status"}][-12:]
    compact = [{"call": h["command"], "reply": h["reply"]} for h in ([latest] if latest else []) + recent]
    if reconsider:
        return ("Review these certified programs against the complete request, using the attached first-person "
                "image and current public observations. A program that navigates to another room checks its target "
                "after arrival. The target need not be visible from the starting room. When the destination and "
                "object are specified and the offered program covers the complete request, return "
                '{"use":"exact listed name"}. If information is missing, return {"blocked":"what is missing"} '
                'or inspect it first with {"call":{"skill":"inspect","label":"object"}}. Choose one JSON object.\n'
                + json.dumps({"request":task, "programs":[{"name":v["name"], "description":v["description"]}
                              for v in available], "prior_turns":prior_turns, "public_history":compact, "feedback":pending}, ensure_ascii=False))
    names = allowed_actions(contract) if contract else PRIMITIVES
    return (
        "You operate a mobile manipulator in a simulated apartment. The attached frame is the latest robot "
        "camera. Only the current task authorizes action. Earlier turns are context for references and never additional commands. Choose the next action, then wait for its result. Use the measured "
        "pose, held object, object memory and actual skill replies. Move via navigate_room; use search, dock "
        "before picking or placing. Travel with a grasped item in carry pose. Check the requested final state "
        "before saying done. A failed call changes what to try. The benchmark rooms are kitchen, bedroom, living. Use room names from current status in other homes. "
        "In an unfamiliar home use explore for a new viewpoint and remember_room only after recognizing the room in RGB. "
        "Use recall(label) to retrieve previous sightings and their times; use before to query older sightings. "
        "Visit remembered targets first. After a miss, choose a plausible observed support and search_near it, "
        "or search for that support first. Treat its location as a hypothesis until you see the object. "
        "The target labels include bottle, desk, drawer handle, cardboard box and green wastebasket. "
        "Room-qualified memory labels such as bedroom/desk identify an observed instance. "
        "For a support query, use predicate on. An unknown relation requires more observation.\n"
        "An entry in learned_motor_calls is a validated zero-argument primitive. To invoke it, "
        'use {"call":{"skill":"exact listed motor name"}}.\n'
        "Reply with exactly one JSON object using one of these forms:\n"
        '{"call":{"skill":"search","label":"bottle"}} for one primitive; '
        '{"use":"validated_skill_name"} for a registered program; {"verify_desk":true} to inspect the '
        'remembered desk outlined in its full camera view; {"locate":"object label"} to find a target in the current RGB; {"done":"brief observed outcome"}; or {"blocked":"reason"}.\n'
        "For a new reusable procedure missing from the catalog, propose bounded skill code instead of "
        "executing the draft. Use this only if the request matches a physical validation contract below: "
        '{"propose":{"contract":"contract_id","program":{"name":"snake_case_name","description":"...",'
        '"steps":[{"skill":"..."},{"when":"consistent","then":[{"skill":"..."}]}]}}}. '
        "Combined physical goals can use all:key1+key2 (two to four keys). If a contract is specified, use it exactly. "
        "Branches require an earlier relation and accept consistent, contradicted or unknown. Only primitive "
        "calls, these branches and a one-time recovery {\"retry\":call,\"after\":[...]} for a failed search, inspect, search_near, dock or navigate_room are legal. If the request requires an unavailable tool or no matching "
        "physical evaluator exists for the proposed skill, report blocked. Never claim evidence you did not see.\n"
        + json.dumps(dict(task=task, primitive_arguments={k:PRIMITIVES[k] for k in sorted(names)}, validated_skills=available,
                          skill_behavior={k: v for k, v in SKILL_BEHAVIOR.items() if k in names},
                          learned_motor_calls=motor_menu(motors or {}),
                          required_contract=contract,
                          physical_contracts=contracts(), remaining_calls=remaining, public_history=compact,
                          prior_turns=prior_turns, prior_experiences=examples, planner_feedback=pending), ensure_ascii=False)
    )


class QwenPlanner:
    def __init__(self, checkpoint, device):
        from household.visual_desk import DeskObserver
        self.eye = DeskObserver(checkpoint, device)
        self.reviewer = ContractReviewer(ExpertRouter(observer=self.eye))

    def choose(self, instructions, frame, max_tokens):
        import torch
        from PIL import Image
        processor, model = self.eye.processor, self.eye.model
        content = [{"type": "text", "text": instructions}]
        images = None
        if frame is not None:
            with Image.open(frame) as im:
                images = [im.convert("RGB")]
            content.insert(0, {"type": "image"})
        message = [{"role": "user", "content": content}]
        text = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
        batch = processor(text=[text], images=images, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            ids = model.generate(**batch, do_sample=False, max_new_tokens=max_tokens)
        return processor.batch_decode(ids[:, batch.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()


def parse_decision(raw, contract=None, motors=None, offered=()):
    text = raw.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    decision = json.loads(fence.group(1) if fence else text)
    if not isinstance(decision, dict) or len(decision) != 1 or not ACTION.issuperset(decision):
        raise ValueError("expected exactly one legal planner action")
    kind, value = next(iter(decision.items()))
    if kind == "call" and isinstance(value, dict):
        if set(value) == {"skill", "label"} and value["skill"] == "locate":
            kind, value = "locate", value["label"]
        elif set(value) == {"skill"} and isinstance(value["skill"], str) and value["skill"] in offered:
            kind, value = "use", value["skill"]
    if kind == "call":
        validate_call(value)
        if value["skill"] not in (motors or {}) and value["skill"] not in (allowed_actions(contract) if contract else PRIMITIVES):
            raise ValueError("primitive exceeds the specified physical contract")
    elif kind == "propose":
        if not isinstance(value, dict) or set(value) != {"contract", "program"}:
            raise ValueError("missing program or trusted contract")
        if contract and value["contract"] != contract:
            raise ValueError("draft does not match the specified physical contract")
        if isinstance(value["program"], dict) and "primitive" in value["program"]:
            raise ValueError("motor authoring belongs to the simulation teacher")
        check_contract(value["program"], value["contract"], motors=motors)
    elif kind == "locate":
        if not valid_value("label", value):
            raise ValueError("locate expects a short object label")
    elif kind == "verify_desk":
        if value is not True:
            raise ValueError("verify_desk expects true")
    elif not isinstance(value, str) or not value.strip() or len(value) > 500:
        raise ValueError("expected a brief name or report")
    return kind, value


def latest_frame(ep):
    candidates = ((int(m[1]), f) for f in ep.glob("view-*.jpg") if (m := FRAME.fullmatch(f.name)))
    try:
        return max(candidates)[1]
    except ValueError as error:
        raise RuntimeError("episode has no public camera image; issue look before starting") from error


def public_call(ep, command):
    with connect(ep / "agent.sock") as sock:
        sock.settimeout(1200)
        send(sock, command=json.dumps(command))
        return json.loads(str(receive(sock)["result"]))


def checkpoint(path, state):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        json.dump(state, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def program_bound(steps, expert=False):
    # An original expert may query status and dock after a missed search.
    return sum(3 if expert and step["skill"] == "search" else 1 for step in program_calls(steps))


def initial(task, budget, episode, runtime, contract=None):
    return dict(task=task, budget=budget, contract=contract, runtime=runtime, episode=str(episode), state="running",
                calls=[], decisions=[], feedback="", pending=None, report=None)


def ready_to_resume(state, ep, runtime, store, confirm_location=False):
    if any(row["reply"] is None for row in state["calls"]):
        raise RuntimeError("dispatch interrupted; inspect this episode before starting a new session")
    if confirm_location:
        previous = state.get("retrieval_preflight", {}).get("outcome", {})
        if state["state"] != "awaiting_confirmation" or previous.get("selected") != "clarify":
            raise ValueError("this session has no confirmed alternate location awaiting approval")
        if state["episode"] != str(ep) or state["runtime"] != runtime:
            raise ValueError("the proposed location belongs to a different episode or controller")
        if state["contract"] and not {"navigate_room","dock","pick","carry"} <= allowed_actions(state["contract"]):
            raise ValueError("retrieval exceeds the specified motion contract")
        state["confirmation_start"] = len(state["calls"])
    elif state["state"] == "awaiting_validation":
        item = state["pending"]
        versions = store.catalog(runtime)
        if not any((v["name"], v["digest"], v["contract"]) ==
                   (item["name"], item["digest"], item["contract"]) for v in versions):
            return False
        state.setdefault("validated_skills", []).append({**item, "runtime":runtime, "resumed_episode":str(ep)})
        state["feedback"] = "Validation passed. The registered program is now available: " + item["name"]
        state["pending"] = None
        state["reroute_after_validation"] = True
    elif state["state"] == "awaiting_confirmation":
        raise ValueError("this session requires explicit user confirmation of the proposed source")
    elif state["state"] != "running":
        raise ValueError("this session already ended")
    elif state["episode"] != str(ep):
        raise ValueError("a running task belongs to its original episode")
    elif state["runtime"] != runtime:
        raise ValueError("controller changed during a running task")
    state.update(episode=str(ep), runtime=runtime, state="running")
    return True


def queue_program(data, state, turn, program, contract):
    key = stage(data, program, contract)
    pending = {"id":key, "name":program["name"], "digest":fingerprint(program), "contract":contract}
    turn["staged_draft"] = pending.copy()
    state.update(state="awaiting_validation", pending=pending)


def latest_public_status(state, ep):
    return next((row["reply"]["result"] for row in reversed(state["calls"])
                 if row["episode"] == str(ep) and row["command"] == {"skill":"status"} and row["reply"]["ok"]), {})


def synthesize_gap(data, ep, state, model):
    from scripts.learn_skill import synthesize

    request = state["synthesis_request"]
    frame = ep / request["frame"]
    status = latest_public_status(state, ep)
    program, examples, attempts = synthesize(data, state["task"], state["contract"], frame, model, status)
    turn = {"episode":str(ep), "frame":frame.name, "frame_sha256":request["frame_sha256"],
            "source_route_index":request["route_index"], "experience_ids":[r["experience_id"] for r in examples],
            "synthesis_attempts":attempts, "compiled_program":program}
    state["decisions"].append(turn)
    if program is None:
        state.update(state="blocked", report="Proposed code did not pass the physical contract and compiler.")
    else:
        queue_program(data, state, turn, program, state["contract"])
    state["synthesis_request"] = None


def bind_requested_outcome(state, turn, frame, model):
    binding = infer_contract(state["task"], frame, model)
    turn["contract_selection"] = binding
    if binding["selected"] is None:
        state.update(state="blocked", report=binding["reason"])
        return False
    state.update(contract=binding["selected"], contract_source="inferred_from_request")
    return True


def fetch_after_confirmation(state, dispatch, save):
    """A second user turn authorized the new source. Never replay a sent motor command."""
    first = state["confirmation_start"]
    before = state["retrieval_preflight"]["outcome"]
    request = state["retrieval_preflight"]["request"]
    steps = confirmed_retrieval_steps(request, before["last_confirmed"])
    if first + len(steps) > state["budget"]:
        state.update(state="budget_exhausted", report="Not enough calls to recheck and retrieve the object.")
        save()
        return
    subject = request["subject"]
    for i, command in enumerate(steps, first):
        if i < len(state["calls"]):
            row = state["calls"][i]
            if row["command"] != command or row["reply"] is None:
                raise RuntimeError("confirmed retrieval interrupted; inspect the original episode")
            reply = row["reply"]
        else:
            reply = dispatch(command)
        result = reply.get("result", {})
        skill = command["skill"]
        if skill == "resolve_retrieval":
            if not reply.get("ok") or not confirmation_matches(result, before):
                report = clarification(request, result) if result.get("selected") == "clarify" else needs_location(request, result)
                state.update(state="awaiting_confirmation", report=report,
                             retrieval_preflight={"request":request,"outcome":result})
                state.pop("confirmation_start")
                save()
                return
            continue
        required = {"navigate_room":("arrived", True), "dock":("seen", True),
                    "pick":("lifted", subject), "carry":("carrying", subject)}
        field, expected = required[skill]
        if not reply.get("ok") or result.get(field) != expected:
            state.update(state="blocked", report=f"Retrieval stopped at {skill}: " + str(reply))
            save()
            return
    report = ("我已在确认的位置取到物体，正在夹持。" if request["language"] == "zh"
              else f"I retrieved the {subject} at the confirmed location and am holding it.")
    state.update(state="public_postconditions_met", report=report)
    save()


def drive(data, ep, state, save, model, store, max_tokens, call=public_call, router=None, planner_factory=None, live_teacher_rounds=0):
    """Each dispatch is checkpointed before sending; a lost reply cannot be silently replayed."""
    def dispatch(command):
        if len(state["calls"]) >= state["budget"]:
            raise RuntimeError("call budget exhausted")
        if Path((data / "active-run").read_text().strip()) != ep:
            raise RuntimeError("active episode changed")
        row = {"episode": str(ep), "command": command, "reply": None}
        state["calls"].append(row)
        save()
        if command == {"verify_desk": True}:
            from household.visual_desk import read_desk_view
            row["reply"] = {"ok": True, "result": read_desk_view(data, ep, observer=model.eye)}
        elif "locate" in command:
            from household.visual_grounding import ground_target
            from PIL import Image
            frame = latest_frame(ep)
            with Image.open(frame) as pixels:
                result = ground_target(model.eye, pixels.convert("RGB"), command["locate"])
            row["reply"] = {"ok":True, "result":dict(result, frame=frame.name)}
        else:
            row["reply"] = call(ep, command)
        save()
        return row["reply"]

    if not any(c["episode"] == str(ep) for c in state["calls"]):
        if len(state["calls"]) >= state["budget"]:
            state.update(state="budget_exhausted", report="No calls left to initialize the new episode.")
            save()
            return
        reply = dispatch({"skill": "status"})
        if not reply.get("ok"):
            raise RuntimeError("public status unavailable")
    request = retrieval_request(state["task"], latest_public_status(state, ep).get("rooms", {}))
    if request and "retrieval_preflight" not in state:
        command = {"skill":"resolve_retrieval", "subject":request["subject"], "room":request["room"]}
        previous = next((c for c in state["calls"] if c["episode"] == str(ep) and c["command"] == command), None)
        if previous is None and len(state["calls"]) >= state["budget"]:
            state.update(state="budget_exhausted", report="No calls left to check the requested source.")
            save()
            return
        reply = previous["reply"] if previous else dispatch(command)
        outcome = reply.get("result", {}) if reply.get("ok") else {}
        selected = outcome.get("selected")
        state["retrieval_preflight"] = {"request":request, "outcome":outcome}
        if selected == "clarify":
            state.update(state="awaiting_confirmation", report=clarification(request, outcome))
        elif selected != "untracked":
            state.update(state="awaiting_confirmation", report=needs_location(request, outcome))
        save()
    if state["state"] != "running":
        return
    if "confirmation_start" in state:
        fetch_after_confirmation(state, dispatch, save)
        return
    if planner_factory:
        model = planner_factory()
        router = ExpertRouter(observer=model.eye)
    invalid = 0
    while state["state"] in {"running", "blocked"}:
        if state["state"] == "blocked":
            if len(state.get("live_teacher", [])) >= live_teacher_rounds:
                break
            from scripts.simulation_teacher import supervise_failure
            if not supervise_failure(ep, state, save, dispatch):
                break
            invalid = 0
        if state.get("synthesis_request"):
            synthesize_gap(data, ep, state, model)
            save()
            continue
        frame = latest_frame(ep)
        motors = compatible_motors(store.motors(state["runtime"]), state["contract"])
        catalog = store.catalog(state["runtime"])
        if state["contract"]:
            wanted = set(contract_terms(state["contract"]))
            catalog = [v for v in catalog if set(contract_terms(v["contract"])) == wanted]
        catalog = shortlist_skills(state["task"], catalog)
        registered = {v["name"]: v for v in catalog}
        builtins = {v["name"]: v for v in expert_catalog()}
        required = set(contract_terms(state["contract"])) if state["contract"] else None

        def covers(item):
            # Extra outcomes may also change the home, so require the same named postconditions.
            return required is None or set(contract_terms(item["contract"])) == required

        available = {name:v for name,v in registered.items() if covers(v)}
        experts = {name:v for name,v in builtins.items() if covers(v)}
        remaining = state["budget"] - len(state["calls"])
        history = [c for c in state["calls"] if c["episode"] == str(ep)]
        turn = {"episode": str(ep), "frame": frame.name, "frame_sha256": hashlib.sha256(frame.read_bytes()).hexdigest(),
                "remaining_calls": remaining, "experience_ids":[]}
        route_now = router is not None and (state.get("reroute_after_validation") or not any(
            d["episode"] == str(ep) and "route" in d for d in state["decisions"]
        ))
        latest_status = next((h["reply"].get("result", {}) for h in reversed(history)
                              if h["command"] == {"skill": "status"}), {})
        if latest_status.get("unfamiliar") or state.get("previous_attempt") or state.get("stepwise"):
            route_now = False
        if route_now:
            context = latest_status.get("spatial_memory")
            if state.get("prior_turns"):
                context = {"spatial_memory": context, "past_dialogue_for_reference_only": state["prior_turns"]}
            args = {"memory": context} if context is not None else {}
            selection = router.select(state["task"], frame, catalog, **args)
            state.pop("reroute_after_validation", None)
            turn["route"] = selection
            raw_tool = selection["tool"]
            offered = registered.get(raw_tool) or builtins.get(raw_tool)
            route_action = selection["selected"]
            if not required and offered:
                complete, reviews = model.reviewer.review(state["task"], contract_terms(offered["contract"]))
                turn["tool_coverage"] = {"tool":raw_tool, "complete":complete, "reviews":reviews}
                if complete:
                    state.update(contract=offered["contract"], contract_source="verified_menu_tool")
                    required = set(contract_terms(state["contract"]))
                else:
                    route_action = "propose"
            if route_action in ("propose", "inspect") and not required:
                if not bind_requested_outcome(state, turn, frame, model):
                    turn["next_step"] = "blocked"
                    state["decisions"].append(turn)
                    save()
                    break
                required = set(contract_terms(state["contract"]))
                available = {name:v for name,v in registered.items() if covers(v)}
                experts = {name:v for name,v in builtins.items() if covers(v)}
                # A clarification or incomplete initial suggestion can bind to a full,
                # separately checked test, whether a matching tool already exists or not.
                route_action = "reconsider" if experts or available else "propose"
                # The independent language review can resolve the router's
                # abstention in favor of its original image-conditioned choice.
                first = selection.get("first_selection", "")
                first_tool = first.removeprefix("registered.") if first.startswith("registered.") else "expert." + first
                if first_tool in experts or first_tool in available:
                    raw_tool = first_tool
                    offered = experts.get(first_tool) or available[first_tool]
                    route_action = "use"
                    turn["confirmed_first_choice"] = first_tool
            if required and offered and not covers(offered):
                eligible = sorted([*experts, *available])
                turn["coverage_veto"] = {"raw_tool":raw_tool, "offered_contract":offered["contract"],
                                         "required_contract":state["contract"], "eligible_tools":eligible}
                route_action = "reconsider" if eligible else "propose"
            if route_action == "propose" and required and (experts or available):
                # Even when the model itself asked for a new skill, offer known complete providers first.
                route_action = "reconsider"
            if route_action == "reconsider":
                eligible = sorted([*experts, *available])
                state["reconsider_tools"] = eligible
                state["feedback"] = ("The previous choice did not identify a complete, certified program. "
                                     "Choose a complete tool, observe, or report ambiguity: " + json.dumps(eligible))
            elif route_action == "propose" and state.get("compose_on_miss"):
                state["feedback"] = ("No complete program is available. Carry out the current instruction by calling "
                                     "its permitted public skills in sequence, rechecking each reply.")
                turn["next_step"] = "compose_from_public_calls"
                state["decisions"].append(turn)
                save()
                continue
            elif route_action == "propose":
                state["synthesis_request"] = {"route_index":len(state["decisions"]), "frame":frame.name,
                                              "frame_sha256":turn["frame_sha256"]}
            elif route_action == "inspect":
                state["feedback"] = "The tool selector found the instruction ambiguous. Inspect or report what needs clarification."
            else:
                raw = json.dumps({"use":raw_tool})
            if route_action in ("propose", "inspect", "reconsider"):
                turn["next_step"] = route_action
                state["decisions"].append(turn)
                save()
                continue
        else:
            examples = retrieve(data, state["task"])
            turn["experience_ids"] = [e["experience_id"] for e in examples]
            if latest_status.get("spatial_memory") is not None and history[-1]["command"] != {"skill": "status"} and remaining > 1:
                reply = dispatch({"skill": "status"})
                if not reply.get("ok"):
                    state.update(state="blocked", report="Spatial state unavailable for replanning.")
                    save()
                    break
                remaining -= 1
                history = [h for h in state["calls"] if h["episode"] == str(ep)]
            instructions = prompt(state["task"], history, [*experts.values(), *available.values()], remaining,
                                  state["feedback"], state["contract"], examples, reconsider=bool(state.get("reconsider_tools")), motors=motors,
                                  prior_turns=state.get("prior_turns", []))
            if state.get("reconsider_tools") and isinstance(router, ExpertRouter):
                offered = [*experts.values(), *available.values()]
                name, scores = router.select_compatible(state["task"], offered, frame, latest_status)
                turn["compatible_program_scores"] = scores
                raw = json.dumps({"use": name} if name else {"blocked": "No applicable complete program was selected."})
            else:
                raw = model.choose(instructions, frame, max_tokens)
        turn["model_output"] = raw
        state["decisions"].append(turn)
        save()
        try:
            action, value = parse_decision(raw, state["contract"], compatible_motors(motors, state["contract"]),
                                           offered=(*experts, *available))
            if state.get("reconsider_tools"):
                observing = action in ("locate", "verify_desk", "blocked") or (
                    action == "call" and value["skill"] in ("status", "look", "inspect", "relation"))
                if not observing and not (action == "use" and value in state["reconsider_tools"]):
                    raise ValueError("choose a covering program, inspect available evidence, or report blocked")
            if action == "use":
                if value in experts:
                    bound = program_bound(expert_steps(experts[value]["contract"]), expert=True)
                elif value in available:
                    program = store.resolve(value, state["runtime"], available[value]["digest"])
                    bound = program_bound(program["steps"])
                else:
                    raise ValueError("tool unavailable for this controller or contract")
                if bound > remaining:
                    raise ValueError("tool exceeds the remaining call budget")
        except (TypeError, ValueError) as error:
            state["feedback"] = "Previous output rejected: " + str(error)
            turn["rejected"] = str(error)
            invalid += 1
            if invalid >= 3:
                state.update(state="blocked", report="Three invalid planner decisions")
            save()
            continue
        invalid = 0
        state["feedback"] = ""
        if action == "done" and state["contract"] == "fold-shirt":
            state.update(state="blocked", report="No verified fold after reaching the bedroom.")
        elif action == "done" and state["contract"] == "fold-return":
            rows = [{"command": r["command"], **r["reply"]} for r in history]
            proof = manipulation_outcome(state["contract"], rows, latest_status.get("rooms"))
            if proof:
                state.update(state="public_postconditions_met", report=proof["report"], report_source="public_calls")
            else:
                state.update(state="blocked", report="The available observations do not verify the complete requested outcome.")
        elif action == "done" and (missing := missing_transfer(state["contract"], history)):
            marker = [len(history), missing]
            if not remaining or state.get("missing_transfer") == marker:
                state.update(state="blocked", report=missing)
            else:
                state.update(feedback=missing, missing_transfer=marker)
        elif action in ("done", "blocked"):
            state.update(state="agent_reported_done" if action == "done" else "blocked", report=value)
        elif action == "propose":
            if not state["contract"] and router is not None:
                bind_requested_outcome(state, turn, frame, model)
            if state["state"] == "running":
                if state["contract"] == value["contract"]:
                    queue_program(data, state, turn, value["program"], state["contract"])
                else:
                    state.update(state="blocked", report="Draft and whole-instruction physical tests do not match.")
        elif remaining == 0:
            state.update(state="budget_exhausted", report="No calls left; inspect the final observations.")
        elif action == "use" and value in experts:
            state.pop("reconsider_tools", None)
            first_call = len(state["calls"])
            ok = execute_expert(experts[value]["contract"], ep, lambda _, cmd: dispatch(cmd))
            if ok and state["contract"] in ("revisit", "tidy"):
                trace = [{"command": row["command"], **row["reply"]} for row in state["calls"][first_call:]]
                report = finished_desk_task(state["contract"], trace, latest_status.get("rooms", {}))
                if report:
                    state.update(state="public_postconditions_met", report=report, report_source="desk_task_observations")
            state["feedback"] = json.dumps(dict(expert=value, ok=bool(ok)))
            if not ok and state["contract"] == "fold-shirt":
                state.update(state="blocked", report="The task stopped at a skill without a confirmed outcome.")
        elif action == "use":
            state.pop("reconsider_tools", None)
            turn["invoked_version"] = available[value]
            first_call = len(state["calls"])
            save()
            result = run_program(program, dispatch)
            turn["execution"] = {"ok":result["ok"], "relation":result["state"], "calls":len(result["trace"]),
                                 "recovery_triggered":result["recovery_triggered"]}
            state["feedback"] = json.dumps(dict(registered=value, ok=result["ok"], state=result["state"]))
            status = next((row["reply"].get("result", {}) for row in history if row["command"] == {"skill": "status"}), {})
            outcome = registered_outcome(state["contract"], available[value], result, status.get("rooms"))
            if outcome is not None:
                turn["public_completion"] = dict(outcome["evidence"], contract=state["contract"],
                                                 program_sha256=result["program_sha256"],
                                                 first_session_call=first_call + 1)
                state.update(state="public_postconditions_met", report=outcome["report"],
                             report_source="registered_program_public_replies")
        else:
            dispatch(value if action == "call" else {action:value})
        if state["contract"] == "fold-shirt" and state["state"] == "running":
            observed = bedroom_fold_observed(state["calls"], ep)
            if observed is True:
                state.update(state="public_postconditions_met", report="I reached the bedroom and verified the fold on the bed.",
                             report_source="bedroom_arrival_and_fold_observation")
            elif observed is False:
                state.update(state="blocked", report="Bedroom arrival or the final folded shape could not be verified.")
        save()


@contextmanager
def controller_lock(data):
    directory = data / "benchmarks"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "controller.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("controller is owned by another agent or experimental run") from error
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    job = parser.add_mutually_exclusive_group(required=True)
    job.add_argument("--task", help="household instruction, in natural language")
    job.add_argument("--resume", metavar="SESSION_ID", help="resume validation or an explicitly confirmed retrieval in an active episode")
    parser.add_argument("--live-teacher-rounds", type=int, default=0,
                        help="maximum in-episode teacher interventions for a blocked physical task")
    parser.add_argument("--confirm-location", action="store_true", help="approve the alternate source in this resumed session")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--model", type=Path, help="local model directory; default is the pinned project Qwen3-VL-8B")
    parser.add_argument("--contract", help="restrict actions and proposals to this named physical goal or conjunction")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--compose-on-miss", action="store_true", help="execute available public actions when a full program is missing")
    parser.add_argument("--stepwise", action="store_true", help="choose the next public operation or program directly from observations")
    parser.add_argument("--budget", type=int, choices=range(1, MAX_CALLS+1), default=MAX_CALLS)
    parser.add_argument("--max-tokens", type=int, default=640)
    parser.add_argument("--preview-image", type=Path, help="one decision on a saved public RGB, without controlling a robot")
    parser.add_argument("--route-only", action="store_true", help="rank available tools for a preview image")
    parser.add_argument("--preview-status", type=Path, help="optional public status reply JSON for the offline preview")
    args = parser.parse_args()
    if args.live_teacher_rounds < 0:
        parser.error("live-teacher-rounds must be nonnegative")
    if args.confirm_location and not args.resume:
        parser.error("--confirm-location requires --resume SESSION_ID")
    if args.contract:
        try:
            contract_terms(args.contract)
        except ValueError as error:
            parser.error(str(error))
    if not 16 <= args.max_tokens <= 2048:
        parser.error("--max-tokens must be between 16 and 2048")
    if args.route_only and not args.preview_image:
        parser.error("--route-only requires --preview-image")
    if args.preview_status and not args.preview_image:
        parser.error("--preview-status requires --preview-image")
    data = args.data.resolve()
    model_path = args.model or data / "models/Qwen3-VL-8B-Instruct"
    if args.preview_image:
        if args.device == "auto":
            args.device = "cpu"
        if not args.task:
            parser.error("--preview-image requires --task")
        history = []
        if args.preview_status:
            history.append({"command":{"skill":"status"}, "reply":json.loads(args.preview_status.read_text())})
        model = QwenPlanner(model_path, args.device)
        result = {"mode":"preview", "task":args.task, "frame":args.preview_image.name,
                  "image_sha256":hashlib.sha256(args.preview_image.read_bytes()).hexdigest(),
                  "model":str(model_path), "device":args.device}
        if args.route_only:
            result["route"] = ExpertRouter(observer=model.eye).select(
                args.task, args.preview_image, SkillStore(data).catalog(runtime_digest()))
        else:
            examples = retrieve(data, args.task)
            store = SkillStore(data)
            runtime = runtime_digest()
            available = store.catalog(runtime)
            motors = compatible_motors(store.motors(runtime), args.contract)
            instructions = prompt(args.task, history, [*expert_catalog(), *shortlist_skills(args.task, available)],
                                  args.budget, "", args.contract, examples, motors=motors)
            raw = model.choose(instructions, args.preview_image, args.max_tokens)
            result.update(model_output=raw, experience_ids=[e["experience_id"] for e in examples])
            try:
                kind, value = parse_decision(raw, args.contract, motors)
                result["decision"] = {kind:value}
            except (TypeError, ValueError) as error:
                result["rejected"] = str(error)
        print(json.dumps(result, ensure_ascii=False))
        return 1 if "rejected" in result else 0
    if args.resume and not SESSION.fullmatch(args.resume):
        parser.error("invalid session identifier")
    session = args.resume or uuid.uuid4().hex
    path = data / "agent-sessions" / (session + ".json")
    path.parent.mkdir(exist_ok=True)
    with controller_lock(data):
        ep = Path((data / "active-run").read_text().strip())
        if args.device in ("auto", "cuda:0"):
            os.environ["CUDA_VISIBLE_DEVICES"] = (ep / "gpu").read_text().strip()
            args.device = "cuda:0"
        if not (ep / "agent.sock").is_socket():
            raise RuntimeError("start an interactive simulation using robotctl start")
        runtime, store = runtime_digest(), SkillStore(data)
        state = json.loads(path.read_text()) if args.resume else initial(args.task, args.budget, ep, runtime, args.contract)
        if not args.resume and os.environ.get("HOUSE_PRIOR_TURNS"):
            state["prior_turns"] = json.loads(os.environ["HOUSE_PRIOR_TURNS"])
        if args.compose_on_miss:
            state["compose_on_miss"] = True
        if args.stepwise:
            state["stepwise"] = True
        if not args.resume and os.environ.get("HOUSE_PREVIOUS_ATTEMPT"):
            state["previous_attempt"] = json.loads(os.environ["HOUSE_PREVIOUS_ATTEMPT"])
            state["feedback"] = "Previous attempt on this instruction failed. Revise from public observations: " + json.dumps(state["previous_attempt"])
        if args.resume and args.contract and args.contract != state["contract"]:
            parser.error("resumed tasks retain their original physical contract")
        if not args.resume or ready_to_resume(state, ep, runtime, store, args.confirm_location):
            state["model"] = str(model_path)
            state["device"] = args.device
            checkpoint(path, state)
            print(json.dumps({"session":session, "trace":str(path)}), flush=True)
            drive(data, ep, state, lambda: checkpoint(path, state), None, store, args.max_tokens,
                  planner_factory=lambda: QwenPlanner(model_path, args.device), live_teacher_rounds=args.live_teacher_rounds)
        summary = {"session":session, "state":state["state"], "report":state["report"],
                   "pending":state["pending"], "calls":len(state["calls"])}
        if state["state"] == "awaiting_validation":
            summary["handoff"] = {"after_releasing_interactive_simulator":["robotctl","library","validate",state["pending"]["id"]],
                                  "after_validation_and_restart":["robotctl","agent","--resume",session]}
        if state["state"] == "awaiting_confirmation" and state["retrieval_preflight"]["outcome"].get("selected") == "clarify":
            summary["on_user_confirmation"] = ["robotctl", "agent", "--resume", session, "--confirm-location"]
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0 if state["state"] in COMPLETED_STATES | {"awaiting_validation", "awaiting_confirmation"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
