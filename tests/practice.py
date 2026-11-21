"""Exercise repair, physical admission and student reuse without running Isaac or a model."""
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from household.expert_tools import shortlist_skills
from household.skill_programs import compile_program, fingerprint, program_calls, run_program
from household.skill_store import SkillStore
from household.skill_validation import check_contract
from scripts.learn_skill import expand, public_program_context
from scripts.practice import practice
from scripts.simulation_teacher import propose_lesson


FIND = {"skill": "search", "label": "bottle"}
LOOK = {"skill": "look", "tilt_deg": 45}
RULE = {"retry": FIND, "after": [LOOK]}
PROGRAM = {"name": "find_after_miss", "description": "Find a bottle after changing the viewing angle.", "steps": [RULE]}


class RecoveryPrograms(unittest.TestCase):
    def test_retry_once_only_after_observed_failure(self):
        for results, triggered, expected in (([True], [], True), ([False, True], ["0"], True),
                                             ([False, False], ["0"], False)):
            seen = iter(results)
            def call(command):
                return {"ok": True, "result": {"seen": next(seen)} if command == FIND else {}}
            outcome = run_program(PROGRAM, call)
            self.assertEqual(outcome["ok"], expected)
            self.assertEqual(outcome["recovery_triggered"], triggered)
            self.assertEqual([t["command"] for t in outcome["trace"]], [FIND, LOOK, FIND] if triggered else [FIND])
        self.assertEqual(list(program_calls(PROGRAM["steps"])), [FIND, LOOK, FIND])

    def test_recovery_capabilities_and_worst_case_budget(self):
        with self.assertRaises(ValueError):
            compile_program({**PROGRAM, "steps":[{"retry":{"skill":"pick", "label":"bottle"},"after":[LOOK]}]})
        with self.assertRaises(ValueError):
            check_contract({**PROGRAM,"steps":[{"retry":FIND,"after":[{"skill":"pick","label":"bottle"}]}]}, "inventory")
        with self.assertRaises(ValueError):
            compile_program({**PROGRAM, "steps":[RULE] * 9})

    def test_recovery_in_each_position_needs_a_witness(self):
        with TemporaryDirectory() as tmp:
            store = SkillStore(Path(tmp))
            plan = {**PROGRAM, "steps":[RULE, RULE]}
            receipt = dict(contract="inventory", runtime_sha256="r", program_sha256=fingerprint(plan),
                           episode="a", scenario="desk", passed=True, recovery_triggered=["0"])
            other = dict(receipt, episode="b", scenario="floor")
            with self.assertRaises(ValueError):
                store.register_validated(plan, "r", "inventory", [receipt,other], ("desk","floor"))
            other["recovery_triggered"] = ["1"]
            store.register_validated(plan, "r", "inventory", [receipt,other], ("desk","floor"))
            key = fingerprint(plan)
            recipe = {**PROGRAM, "steps":[{"use_skill": key}]}
            self.assertEqual(expand(recipe, [], {key:store.resolve(plan["name"], "r", key)})["steps"], plan["steps"])
            with self.assertRaises(ValueError):
                expand(recipe, [], {})

    def test_large_menu_keeps_relevant_skill_and_newest_version(self):
        entries = [dict(name=f"skill_{i}", description="Open a drawer", contract="drawer") for i in range(40)]
        target = dict(name="bedside_inventory", description="Report bottle on bedroom desk", contract="inventory")
        selected = shortlist_skills("告诉我卧室书桌上的瓶子", entries + [target, dict(target, description="old")])
        self.assertEqual(selected[0], target)
        self.assertEqual(len(selected), 15)


class TeachingLoop(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        self.ep = self.data / "runs" / "test"
        self.ep.mkdir(parents=True)
        (self.ep / "view-0001.jpg").write_bytes(b"onboard")
        (self.ep / "agent.jsonl").write_text(json.dumps({"command":FIND,"ok":True,"result":{"seen":False}})+"\n")
        (self.ep / "evaluator.jsonl").write_text(json.dumps({"t":1,"bottle":[1,0,1]})+"\n")
        self.state = {"runtime":"test", "state":"blocked","contract":"inventory","report":"bottle not seen","decisions":[],"calls":[]}
        self.record = {"events":[]}

    def execute(self, rounds):
        return practice(self.data, "Inspect the bedroom bottle", "inventory", {}, [0,0,0], "cpu", rounds,
                        self.record, lambda: None, student_attempts=1)

    def test_student_revises_before_teacher_and_sees_only_public_evidence(self):
        attempts = []
        def student(data, task, contract, env, *args):
            attempts.append(dict(env))
            return self.ep, "s", self.state
        with patch.dict(os.environ, HOUSE_TEACHER_EVIDENCE="privileged"), \
             patch("scripts.practice.student_episode", side_effect=student), \
             patch("scripts.practice.propose_lesson", return_value={"blocked":"no verified recovery"}) as teacher:
            result = practice(self.data, "Check bottle", "inventory", {}, [0,0,0], "cpu", 1,
                              self.record, lambda: None, student_attempts=2)
        self.assertEqual(result, "teacher_blocked")
        self.assertEqual(len(attempts), 2)
        self.assertNotIn("HOUSE_PREVIOUS_ATTEMPT", attempts[0])
        revision = json.loads(attempts[1]["HOUSE_PREVIOUS_ATTEMPT"])
        self.assertEqual(revision["recent_calls"][0]["observed"], {"seen": False})
        self.assertNotIn("teacher_only_physics", revision)
        self.assertIn("teacher_only_physics", teacher.call_args.args[4]["rollout"])

    def test_teacher_public_prompt_excludes_independent_measurements(self):
        from scripts.simulation_teacher import rollout_evidence
        prompts = []
        def ask(prompt, image):
            prompts.append(prompt)
            return '{"blocked":"no observation"}'
        with patch.dict(os.environ, HOUSE_TEACHER_EVIDENCE="public"):
            evidence = rollout_evidence(self.ep)
            feedback = {"rollout": evidence, "physical_checks": {"private_metric": True},
                        "admission": {"untested_recoveries": [], "trials": [{"checks": {"private_metric": False}}]}}
            propose_lesson({}, [], {}, "inventory", feedback, ask=ask)
        self.assertNotIn("teacher_only_physics", evidence)
        self.assertNotIn("private_metric", prompts[0])

    def test_failed_program_is_not_evidence_of_reuse(self):
        from household.skill_store import student_versions
        decision = {"invoked_version":{"digest":"first"}, "execution":{"ok":False}}
        self.assertEqual(student_versions([decision]), {"first":False})
        self.assertEqual(student_versions([decision, {**decision, "execution":{"ok":True}}]), {"first":True})

    def test_handbook_keeps_code_guidance_and_checked_student_use(self):
        guide = {"when":"Bottle is missing from view.", "procedure":"Look lower before searching again.",
                 "verify":"Check the seen flag."}
        plan = {**PROGRAM, "lesson":guide}
        digest = fingerprint(plan)
        receipts = [dict(episode=str(i), scenario=sc, passed=True, program_sha256=digest,
                         runtime_sha256="r", contract="inventory", recovery_triggered=["0"])
                    for i,sc in enumerate(("desk", "floor"))]
        store = SkillStore(self.data)
        store.register_validated(plan, "r", "inventory", receipts, ["desk", "floor"])
        store.record_use("r", digest, "student", True)
        store.record_use("r", digest, "student", True)
        item, = json.loads((store.path.parent / "handbooks/r.json").read_text())
        self.assertEqual(item["program"], plan)
        self.assertEqual((item["student_trials"], item["student_passes"]), (1, 1))
        self.assertIn(guide["verify"], store.catalog("r")[0]["description"])

    def test_repair_then_reenter_student_and_check_physics(self):
        failed = {**self.state, "state":"agent_reported_done"}
        complete = {**failed,"decisions":[{"invoked_version":{"digest":fingerprint(PROGRAM)}, "execution":{"ok":True}}]}
        def teacher(context, examples, skills, contract, feedback, frame):
            self.assertFalse(feedback["physical_checks"]["inventory"])
            self.assertNotIn("teacher_only_physics", feedback["rollout"])
            return propose_lesson(context, examples, skills, contract, feedback, frame,
                                  ask=lambda prompt, image: json.dumps(PROGRAM))
        with patch("scripts.practice.student_episode", side_effect=[(self.ep,"s1",failed),(self.ep,"s2",complete)]) as student, \
             patch("scripts.practice.physical_checks", side_effect=[{"inventory":False},{"inventory":True}]), \
             patch("scripts.practice.propose_lesson", side_effect=teacher), \
             patch("scripts.practice.sandbox", return_value={"registered":True}):
            self.assertEqual(self.execute(1), "passed")
        self.assertEqual(student.call_count, 2)
        self.assertEqual(self.record["events"][-1]["invoked_versions"], [fingerprint(PROGRAM)])

    def test_authors_get_live_names_and_the_same_observable_guide_test(self):
        from household.skill_validation import GUIDE
        from scripts.simulation_teacher import prepare_lesson
        status = {"rooms":{"study":[0, 1], "living":[2, 3]}}
        expected = public_program_context(GUIDE, status)
        context, _, _ = prepare_lesson(self.data, "Guide me", GUIDE, status)
        self.assertEqual(context["public_interface"], expected)
        self.assertEqual(expected["current_room_ids"], ["study", "living"])
        self.assertIn("living", expected["validation_room_ids"])
        self.assertIn("bedroom/desk", expected["test_requirements"])
        self.assertNotIn("test_requirements", public_program_context("drawer", status))

    def test_live_demonstration_returns_observation_to_student_in_same_episode(self):
        from scripts.agent_loop import drive, initial
        from unittest.mock import Mock

        state = initial("Find the bottle", 6, self.ep, "runtime", "inventory")
        (self.data / "active-run").write_text(str(self.ep))
        model = Mock()
        model.choose.side_effect = [json.dumps({"call":FIND}), json.dumps({"blocked":"bottle unseen"}),
                                    json.dumps({"done":"observed the new viewpoint"})]
        def dispatch(ep, cmd):
            self.assertEqual(ep, self.ep)
            return {"ok":True, "result":{"seen":False} if cmd == FIND else {"camera":"fresh view"}}
        with patch.dict("os.environ", {"HOUSE_TEACHER_EVIDENCE":"privileged"}), patch("scripts.simulation_teacher.ask_astra", return_value=json.dumps({"call":LOOK})) as teacher:
            drive(self.data, self.ep, state, lambda:None, model, SkillStore(self.data), 64,
                  call=dispatch, live_teacher_rounds=1)
        self.assertEqual([r["command"] for r in state["calls"]], [{"skill":"status"}, FIND, LOOK])
        self.assertEqual(state["live_teacher"][0]["failed_call"], 2)
        self.assertEqual(state["live_teacher"][0]["recovery_call"], 3)
        self.assertIn("teacher_only_physics", teacher.call_args.args[0])
        resumed_prompt = model.choose.call_args.args[0]
        self.assertIn("fresh view", resumed_prompt)
        self.assertNotIn("teacher_only_physics", resumed_prompt)
        self.assertEqual(state["state"], "agent_reported_done")

    def test_live_teacher_cannot_repeat_failed_manipulation(self):
        from scripts.simulation_teacher import supervise_failure
        from unittest.mock import Mock

        pick = {"skill":"pick", "label":"bottle"}
        state = dict(self.state, task="Deliver the bottle", contract="delivery", budget=4, calls=[
            {"command":pick, "reply":{"ok":False, "error":"no confirmed grasp"}, "episode":str(self.ep)}])
        dispatch = Mock()
        with patch("scripts.simulation_teacher.ask_astra", return_value=json.dumps({"call":pick})) as teacher:
            self.assertFalse(supervise_failure(self.ep, state, lambda:None, dispatch))
            self.assertFalse(supervise_failure(self.ep, state, lambda:None, dispatch))
        teacher.assert_called_once()
        dispatch.assert_not_called()
        self.assertEqual(state["state"], "blocked")

    def test_success_with_live_assistance_requires_unassisted_reuse(self):
        assisted = dict(self.state, state="agent_reported_done", live_teacher=[{"failed_call":2, "recovery_call":3}])
        independent = dict(self.state, state="agent_reported_done", decisions=[{"invoked_version":{"digest":fingerprint(PROGRAM)}, "execution":{"ok":True}}])
        with patch("scripts.practice.student_episode", side_effect=[(self.ep,"first",assisted),
                   (self.ep,"last",independent)]) as student, \
             patch("scripts.practice.physical_checks",return_value={"inventory":True}), \
             patch("scripts.practice.propose_lesson",return_value={"program":PROGRAM}) as teacher, \
             patch("scripts.practice.sandbox",return_value={"registered":True}):
            self.assertEqual(self.execute(2), "passed")
        self.assertEqual([c.args[-1] for c in student.call_args_list], [0,0])
        self.assertEqual(teacher.call_args.args[4]["live_demonstrations"], assisted["live_teacher"])

    def test_no_teacher_for_confirmation_or_unbound_outcome(self):
        for state, result in ((dict(self.state,state="awaiting_confirmation"), "awaiting_confirmation"),
                              (dict(self.state,contract=None), "no_bound_physical_test")):
            with patch("scripts.practice.student_episode",return_value=(self.ep,"s",state)), \
                 patch("scripts.practice.propose_lesson") as teacher:
                self.assertEqual(self.execute(1), result)
                teacher.assert_not_called()

    def test_teacher_timeout_uses_only_remaining_budget_without_acting_again(self):
        with patch("scripts.practice.student_episode",return_value=(self.ep,"s",self.state)) as student, \
             patch("scripts.practice.propose_lesson",side_effect=TimeoutError("deadline")) as teacher, \
             patch("scripts.practice.sandbox") as sandbox:
            self.assertEqual(self.execute(2), "teacher_timeout")
        self.assertEqual([e["round"] for e in self.record["events"] if "transport_error" in e], [1,2])
        self.assertEqual(teacher.call_count,2)
        student.assert_called_once()
        sandbox.assert_not_called()

    def test_failed_admission_is_feedback_and_never_a_completion(self):
        receipt = {"registered":False,"trials":[{"episode":self.ep.name,"scenario":"desk","passed":False,
                   "execution_ok":True,"checks":{"inventory":False}}], "untested_recoveries":["0"]}
        with patch("scripts.practice.student_episode",return_value=(self.ep,"s",self.state)) as student, \
             patch("scripts.practice.sandbox",return_value=receipt) as sandbox, \
             patch("scripts.practice.propose_lesson",side_effect=[{"program":PROGRAM},{"blocked":"need another view"}]) as teacher:
            self.assertEqual(self.execute(2), "teacher_blocked")
            self.assertFalse(teacher.call_args.args[4]["admission"]["trials"][0]["checks"]["inventory"])
        self.assertEqual(sandbox.call_count, 1)
        self.assertEqual(student.call_count, 1)
