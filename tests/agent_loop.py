"""Exercise model feedback, the skill registry boundary and bounded physical dispatch."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main

from household.experience import remember
from household.public_outcome import SUPPORT, finished_desk_task, registered_outcome
from household.expert_tools import ExpertRouter, execute_expert
from household.skill_programs import fingerprint, run_program
from household.skill_store import SkillStore
from scripts.agent_loop import drive, initial, parse_decision, ready_to_resume


class ScriptedModel:
    def __init__(self, *actions):
        self.actions = iter(actions)
        self.requests = []

    def choose(self, prompt, frame, max_tokens):
        self.requests.append((prompt, frame.name if frame is not None else None))
        return json.dumps(next(self.actions))


ROOMS = {"bedroom": [-6, .1], "living": [1.4, .4], "kitchen": [5, -.4]}


def guide_reply(command, relation="consistent"):
    skill = command["skill"]
    if skill == "status" or skill == "look":
        result = {"rooms": ROOMS}
    elif skill == "watch":
        result = {"watch": command["labels"]}
    elif skill in ("search", "dock"):
        result = {"seen": True, "label": command["label"].split("/")[-1], "xyz": [-8.9, 1.9, .7]}
    elif skill == "navigate_room":
        result = {"arrived": True, "xy": ROOMS[command["room"]]}
    elif skill == "relation":
        result = {"state": relation, "predicate": "on", "subject_stamp": 3.5, "reference_stamp": 3.1}
    else:
        result = {"held": None, "settled_seconds": 1.4}
    return {"ok": True, "result": result}


def guide_program():
    source = Path(__file__).resolve().parents[1] / "tasks/generated/conditional_guide.json"
    return json.loads(source.read_text())


class AgentLoop(TestCase):
    def test_public_locator_and_offered_expert_in_call_form(self):
        self.assertEqual(parse_decision('{"call":{"skill":"locate","label":"drawer handle"}}'),
                         ("locate", "drawer handle"))
        named = '{"call":{"skill":"expert.tidy"}}'
        self.assertEqual(parse_decision(named, offered=["expert.tidy"]), ("use", "expert.tidy"))
        with self.assertRaises(ValueError):
            parse_decision(named, offered=["expert.drawer"])

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name)
        self.ep = self.data / "episode"
        self.ep.mkdir()
        (self.data / "active-run").write_text(str(self.ep))
        (self.ep / "view-0002.jpg").write_bytes(b"camera2")
        self.store = SkillStore(self.data)

    def test_new_frame_and_failed_feedback_reach_model_before_next_dispatch(self):
        state = initial("Find the desk", 3, self.ep, "runtime")
        model = ScriptedModel({"call":{"skill":"search","label":"desk"}},
                              {"call":{"skill":"look","tilt_deg":32}}, {"blocked":"desk still unobserved"})
        calls = []

        def call(ep, command):
            calls.append(command["skill"])
            if command["skill"] == "search":
                (ep / "view-0010.jpg").write_bytes(b"new camera")
                return {"ok":False, "error":"desk occluded"}
            return {"ok":True, "result":{}}

        drive(self.data, self.ep, state, lambda: None, model, self.store, 50, call)
        self.assertEqual(calls, ["status", "search", "look"])
        self.assertEqual(model.requests[1][1], "view-0010.jpg")
        self.assertIn("desk occluded", model.requests[1][0])
        self.assertEqual(state["state"], "blocked")

    def test_draft_requires_independent_registration_before_resume(self):
        program = {"name":"settle_and_check","description":"Wait and observe the robot.",
                   "steps":[{"skill":"settle"},{"skill":"status"}]}
        state = initial("Settle before inspecting", 7, self.ep, "r", "inventory")
        model = ScriptedModel({"propose":{"program":program,"contract":"inventory"}})
        reply = lambda ep, cmd: {"ok":True,"result":{}}
        drive(self.data,self.ep,state,lambda:None,model,self.store,50,reply)
        self.assertEqual([c["command"]["skill"] for c in state["calls"]], ["status"])
        self.assertEqual(state["state"], "awaiting_validation")
        self.assertFalse(ready_to_resume(state,self.ep,"r",self.store))
        scenarios = ("desk","floor")
        receipts = [dict(episode="fresh-"+s,scenario=s,passed=True,program_sha256=fingerprint(program),
                         runtime_sha256="r",contract="inventory") for s in scenarios]
        self.store.register_validated(program,"r","inventory",receipts,scenarios)
        self.assertTrue(ready_to_resume(state,self.ep,"r",self.store))
        model = ScriptedModel({"use":"settle_and_check"}, {"done":"Checked status after settling."})
        drive(self.data,self.ep,state,lambda:None,model,self.store,50,reply)
        self.assertEqual([c["command"]["skill"] for c in state["calls"]], ["status","settle","status"])

    def test_gap_uses_experience_validates_then_reroutes_same_instruction(self):
        task = "Report on the bottle, then guide me back only if it was on the desk."
        contract = "guide_to_desk_if_bottle_present"
        state = initial(task, 24, self.ep, "r", contract)
        guide = guide_program()
        steps = guide["steps"]
        prefix = next(i for i, step in enumerate(steps) if "when" in step)
        experience = remember(self.data, "Observe bottle and desk and report from living room.", steps[:prefix])
        observed = []

        class Router:
            def select(inner, instruction, frame, catalog):
                observed.append((instruction, frame.name, list(catalog)))
                if not catalog:
                    return {"selected":"inventory","tool":"expert.inventory"}
                return {"selected":"registered.report_bottle","tool":"report_bottle"}

        model = ScriptedModel({"invalid":123}, {"name":"report_bottle","description":"Guide only if on the desk.",
                                             "steps":[{"example":0,"first":0,"last":prefix-1}, *steps[prefix:]]})
        def reply(ep, cmd):
            return guide_reply(cmd)
        drive(self.data,self.ep,state,lambda:None,model,self.store,50,reply,router=Router())
        self.assertEqual(state["decisions"][0]["experience_ids"], [])
        synthesis = state["decisions"][1]
        self.assertEqual(state["decisions"][0]["route"]["selected"],"inventory")
        self.assertEqual(state["decisions"][0]["coverage_veto"]["eligible_tools"],[])
        self.assertEqual(synthesis["source_route_index"], 0)
        self.assertEqual(synthesis["experience_ids"], [experience])
        self.assertIn("rejected", synthesis["synthesis_attempts"][0])
        self.assertEqual(synthesis["compiled_program"]["steps"], steps)
        self.assertEqual(observed,[(task,"view-0002.jpg",[])])
        self.assertEqual(state["state"],"awaiting_validation")
        self.assertEqual([r["command"] for r in state["calls"]], [{"skill":"status"}])

        # Simulate certification in the registry; live physics receipts are a separate experiment.
        program = synthesis["compiled_program"]
        scenarios = ("desk", "floor")
        receipts = [dict(scenario=s, episode=s, passed=True, runtime_sha256="r", contract=contract,
                         program_sha256=fingerprint(program)) for s in scenarios]
        self.store.register_validated(program,"r",contract,receipts,scenarios)
        restored = self.data/"new-episode"
        restored.mkdir()
        (restored/"view-0003.jpg").write_bytes(b"new camera")
        (self.data/"active-run").write_text(str(restored))
        self.assertTrue(ready_to_resume(state,restored,"r",self.store))
        drive(self.data,restored,state,lambda:None,ScriptedModel(),self.store,50,reply,router=Router())
        self.assertEqual(observed[-1][0],task)
        self.assertEqual(observed[-1][2][0]["name"],"report_bottle")
        self.assertEqual(state["decisions"][2]["invoked_version"]["digest"],fingerprint(program))
        self.assertTrue(state["decisions"][2]["execution"]["ok"])
        self.assertEqual(state["state"], "public_postconditions_met")
        self.assertEqual(state["decisions"][2]["public_completion"]["final_location"], "bedroom/desk")
        self.assertIn("returned to that desk", state["report"])
        self.assertEqual(sum(c["command"] == {"skill": "settle"} for c in state["calls"]), 1)

    def test_registered_guide_stops_only_on_a_complete_public_outcome(self):
        from copy import deepcopy
        from household.skill_validation import GUIDE
        program = guide_program()
        version = {"digest": fingerprint(program), "contract": GUIDE}
        def execute(relation):
            return run_program(program, lambda cmd: guide_reply(cmd, relation))
        floor = execute("contradicted")
        summary = registered_outcome(GUIDE, version, floor, ROOMS)
        self.assertEqual(summary["evidence"]["final_location"], "living")
        self.assertIn("stayed in the living room", summary["report"])
        self.assertIsNone(registered_outcome(GUIDE, version, execute("unknown"), ROOMS))
        self.assertIsNone(registered_outcome(GUIDE, dict(version, digest="wrong"), floor, ROOMS))
        self.assertIsNone(registered_outcome(None, version, floor, ROOMS))
        self.assertIsNone(registered_outcome("all:inventory+revisit", version, floor, ROOMS))
        program["steps"][5]["center"] = True
        version["digest"] = fingerprint(program)
        on = execute("consistent")
        self.assertEqual(registered_outcome(GUIDE, version, on, ROOMS)["evidence"]["final_location"], "bedroom/desk")
        floor = execute("contradicted")
        for broken in ("still_moved", "dock_missing", "dock_wrong_target", "query_in_bedroom", "ongoing_watch",
                       "navigation_not_arrived", "other_desk", "failed_call", "missing_stamp"):
            with self.subTest(broken=broken):
                wrong = deepcopy(floor if broken == "still_moved" else on)
                rows = wrong["trace"]
                if broken == "still_moved":
                    rows.extend(on["trace"][-3:])
                elif broken == "dock_missing":
                    del rows[-2]
                elif broken == "dock_wrong_target":
                    rows[-2]["command"]["label"] = "desk"
                elif broken == "query_in_bedroom":
                    rows[5]["result"]["xy"] = ROOMS["bedroom"]
                elif broken == "ongoing_watch":
                    rows[4]["result"]["watch"] = ["bottle"]
                elif broken == "navigation_not_arrived":
                    rows[7]["result"]["arrived"] = False
                elif broken == "other_desk":
                    rows[2]["result"]["xyz"] = [5, 0, .7]
                elif broken == "failed_call":
                    rows[-1]["ok"] = False
                elif broken == "missing_stamp":
                    del rows[6]["result"]["reference_stamp"]
                self.assertIsNone(registered_outcome(GUIDE, version, wrong, ROOMS))

    def test_guide_can_report_after_recovering_a_failed_visual_call(self):
        from household.skill_validation import GUIDE
        program = guide_program()
        search = program["steps"][2]
        program["steps"][2] = {"retry":search, "after":[{"skill":"look", "tilt_deg":36}]}
        attempts = []
        def observe(cmd):
            if cmd == search:
                attempts.append(cmd)
                if len(attempts) == 1:
                    return {"ok":False, "error":"no camera detection"}
            return guide_reply(cmd)
        result = run_program(program, observe)
        version = {"digest":fingerprint(program), "contract":GUIDE}
        evidence = registered_outcome(GUIDE, version, result, ROOMS)["evidence"]
        self.assertEqual(evidence["observation_calls"]["desk"], 5)
        self.assertEqual(evidence["final_location"], "bedroom/desk")
        self.assertFalse(result["trace"][2]["ok"])
        result["recovery_triggered"] = []
        self.assertIsNone(registered_outcome(GUIDE, version, result, ROOMS))

    def test_registered_program_is_a_subtask_without_an_explicit_whole_instruction_contract(self):
        from household.skill_validation import GUIDE
        program = guide_program()
        version = fingerprint(program)
        scenarios = ("desk", "floor")
        receipts = [dict(scenario=v, episode=v, passed=True, runtime_sha256="r", contract=GUIDE,
                         program_sha256=version) for v in scenarios]
        self.store.register_validated(program, "r", GUIDE, receipts, scenarios)
        planner = ScriptedModel({"use":program["name"]}, {"done":"I have reported and returned to the desk."})
        state = initial("Report on the desk, then wait for my next instruction.", 20, self.ep, "r")
        drive(self.data, self.ep, state, lambda:None, planner, self.store, 50,
              lambda ep, command: guide_reply(command))
        self.assertEqual(state["state"], "agent_reported_done")
        self.assertEqual(len(planner.requests), 2)
        self.assertNotIn("public_completion", state["decisions"][0])

    def test_unobservable_request_stops_before_synthesis_or_motion(self):
        class Router:
            def select(inner, task, image, catalog):
                return {"selected":"propose","tool":"propose"}
        state = initial("Cook breakfast.",4,self.ep,"r")
        drive(self.data,self.ep,state,lambda:None,ScriptedModel([]),self.store,50,
              lambda ep,cmd:{"ok":True,"result":{}}, router=Router())
        self.assertEqual(state["state"],"blocked")
        self.assertEqual([r["command"] for r in state["calls"]], [{"skill":"status"}])

    def test_finish_tidy_only_after_observing_the_correct_branch(self):
        support = {"command": SUPPORT, "ok": True, "result": {"state": "consistent"}}
        floor = {**support, "result": {"state": "contradicted"}}
        pick = {"command": {"skill": "pick", "label": "bottle"}, "ok": True, "result": {"lifted": "bottle"}}
        place = {"command": {"skill": "place", "label": "desk"}, "ok": True,
                 "result": {"released": "bottle", "target": "desk"}}
        settle = {"command": {"skill": "settle"}, "ok": True, "result": {"held": None, "settled_seconds": 1.4}}
        self.assertTrue(finished_desk_task("tidy", [support, settle], ROOMS))
        self.assertTrue(finished_desk_task("tidy", [floor, pick, place, support, settle], ROOMS))
        self.assertIsNone(finished_desk_task("tidy", [floor, pick, place, settle], ROOMS))
        self.assertIsNone(finished_desk_task("tidy", [support, pick, place, support, settle], ROOMS))

    def test_wrong_known_route_with_complete_alternative_reconsiders_before_motion(self):
        class Router:
            def select(inner, task, img, catalog):
                return {"selected":"cleanup","tool":"expert.cleanup"}
        state = initial("Report the bottle support",4,self.ep,"r","inventory")
        model = ScriptedModel({"call":{"skill":"dock","label":"bottle"}},
                              {"blocked":"Need the user's confirmation of the desk."})
        drive(self.data,self.ep,state,lambda:None,model,self.store,50,
              lambda ep,cmd:{"ok":True,"result":{}},router=Router())
        self.assertEqual(state["decisions"][0]["route"]["selected"],"cleanup")
        self.assertEqual(state["decisions"][0]["coverage_veto"]["eligible_tools"],["expert.inventory"])
        self.assertEqual(state["decisions"][0]["next_step"],"reconsider")
        self.assertIn("rejected",state["decisions"][1])
        self.assertIn("exact listed name", model.requests[0][0])
        self.assertIn("expert.inventory", model.requests[0][0])
        self.assertNotIn("primitive_arguments", model.requests[0][0])
        self.assertEqual([c["command"] for c in state["calls"]],[{"skill":"status"}])

    def test_trusted_expert_stops_on_failed_memory_fallback(self):
        calls = []
        def robot(ep, command):
            calls.append(command)
            if command["skill"] == "search":
                return {"ok":True,"result":{"seen":False}}
            if command["skill"] == "status":
                return {"ok":True,"result":{"objects":{"bottle":[1,2,3]}}}
            if command["skill"] == "dock":
                return {"ok":False,"error":"target obstructed"}
            return {"ok":True,"result":{}}
        self.assertFalse(execute_expert("delivery",self.ep,robot))
        self.assertEqual([c["skill"] for c in calls[-3:]], ["search","status","dock"])
        self.assertNotIn("pick",[c["skill"] for c in calls])

    def test_invalid_programs_and_contract_mismatch_are_never_dispatched(self):
        for decision in [
            {"call":{"skill":"pick","label":"bottle"}},
            {"call":{"skill":"sh","command":"cmd"}},
            {"propose":{"contract":"cleanup","program":{}}},
            {"propose":{"contract":"inventory","program":{"name":"move_bottle","description":"Pick up a bottle",
                                                       "steps":[{"skill":"pick","label":"bottle"}]}}},
        ]:
            with self.assertRaises(ValueError):
                parse_decision(json.dumps(decision), "inventory")

    def test_bedroom_fold_requires_both_arrival_and_visual_confirmation(self):
        class Router:
            def select(self, task, frame, catalog):
                return {"selected": "fold-shirt", "tool": "expert.fold-shirt"}

        task = "移动到卧室，把床上的体恤叠好。"
        for arrived, folded, success in ((True, True, True), (False, True, False), (True, False, False)):
            with self.subTest(arrived=arrived, folded=folded):
                state = initial(task, 5, self.ep, "r", "fold-shirt")

                def call(ep, command):
                    result = {"navigate_room": {"arrived": arrived}, "fold_shirt": {"folded": folded}}
                    return {"ok": True, "result": result.get(command["skill"], {})}

                drive(self.data, self.ep, state, lambda: None, ScriptedModel(),
                      self.store, 50, call, router=Router())
                self.assertEqual(state["state"], "public_postconditions_met" if success else "blocked")
                if not arrived:
                    self.assertNotIn({"skill": "fold_shirt"}, [row["command"] for row in state["calls"]])

    def test_fold_cannot_be_claimed_by_text_alone_or_requested_under_fetch(self):
        state = initial("Fold the T-shirt on the bed", 4, self.ep, "r", "fold-shirt")
        drive(self.data, self.ep, state, lambda: None, ScriptedModel({"done": "Folded"}),
              self.store, 50, lambda ep, cmd: {"ok": True, "result": {}})
        self.assertEqual(state["state"], "blocked")
        with self.assertRaises(ValueError):
            parse_decision(json.dumps({"call": {"skill": "fold_shirt"}}), "fetch")

    def test_near_tied_experts_defer_without_substituting_a_motor_program(self):
        from PIL import Image

        class Observer:
            def select(inner, rgb, question, symbols):
                self.assertIn("an extra registered action", question)
                self.assertNotIn("private-evaluator-field", question)
                return 0, [3.0, 2.0, 1.0] + [0.0] * (len(symbols)-3)

        class Router(ExpertRouter):
            def text_scores(inner, question, letters):
                return [4.0, 3.98, 1.0, 1.2, 1.0]

        catalog = [{"name":"extra", "description":"an extra registered action", "contract":"private-evaluator-field"}]
        out = Router(observer=Observer()).select("Handle both items",Image.new("RGB",(8,8)),catalog)
        self.assertEqual(out["first_selection"],"delivery")
        self.assertEqual(out["review_winner"],"delivery")
        self.assertTrue(out["near_tied_programs"])
        self.assertEqual(out["selected"],"propose")
        self.assertIn("registered.extra",out["scores"])

    def test_budget_and_ambiguous_transport_failure(self):
        state = initial("Observe once",1,self.ep,"r")
        model = ScriptedModel({"call":{"skill":"pick","label":"bottle"}})
        drive(self.data,self.ep,state,lambda:None,model,self.store,50,
              lambda ep,cmd:{"ok":True,"result":{}})
        self.assertEqual(len(state["calls"]),1)
        self.assertEqual(state["state"],"budget_exhausted")
        state = initial("Observe once",2,self.ep,"r")

        def disconnect(ep, cmd):
            raise EOFError("lost reply")

        with self.assertRaises(EOFError):
            drive(self.data,self.ep,state,lambda:None,model,self.store,50,disconnect)
        with self.assertRaisesRegex(RuntimeError,"dispatch interrupted"):
            ready_to_resume(state,self.ep,"r",self.store)


if __name__ == "__main__":
    main()
