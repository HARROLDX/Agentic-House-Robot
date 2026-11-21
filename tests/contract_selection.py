"""Exercise an unannotated instruction from gap detection to a registered-skill validation handoff."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main

from household.contract_selection import ContractReviewer, candidates, infer_contract
from household.experience import remember
from household.skill_store import SkillStore
from household.skill_validation import GUIDE
from scripts.agent_loop import drive, initial


class Model:
    def __init__(self, *outputs, accepted=()):
        self.outputs = iter(outputs)
        self.accepted = accepted
        self.reviewer = self

    def choose(self, prompt, frame, budget):
        return json.dumps(next(self.outputs))

    def review(self, task, terms):
        return tuple(terms) in self.accepted, {"tested": list(terms)}


class Router:
    def __init__(self, route="propose"):
        self.route = route

    def select(self, task, image, catalog):
        return {"selected":self.route, "tool":self.route if self.route=="propose" else "expert."+self.route}


class ContractSelectionTest(TestCase):
    def test_natural_language_only_stages_a_trace_derived_guide(self):
        with TemporaryDirectory() as folder:
            data = Path(folder)
            ep = data / "episode"; ep.mkdir()
            (ep/"view-0002.jpg").write_bytes(b"rgb")
            (data/"active-run").write_text(str(ep))
            p = Path(__file__).resolve().parents[1]/"tasks/generated/conditional_guide.json"
            guide = json.loads(p.read_text())
            first = next(i for i,s in enumerate(guide["steps"]) if "when" in s)
            exp = remember(data, "Observe bedroom desk and bottle and report to living room", guide["steps"][:first])
            task = "Inspect the bedroom bottle and report from the living room. Guide back only if the desk supported it."
            model = Model(["I"], {**guide,"steps":[{"example":0,"first":0,"last":first-1},*guide["steps"][first:]]}, accepted=[(GUIDE,)])
            state = initial(task, 24, ep, "controller")
            drive(data,ep,state,lambda:None,model,SkillStore(data),80,
                  lambda ep,cmd:{"ok":True,"result":{}}, Router())
            self.assertEqual(state["state"],"awaiting_validation")
            self.assertEqual(state["contract_source"],"inferred_from_request")
            self.assertEqual(state["pending"]["contract"],GUIDE)
            self.assertEqual(state["decisions"][0]["route"]["selected"],"propose")
            self.assertEqual(state["decisions"][0]["contract_selection"]["selected"], GUIDE)
            self.assertEqual(state["decisions"][1]["experience_ids"],[exp])
            self.assertEqual([r["command"] for r in state["calls"]],[{"skill":"status"}])
            self.assertEqual(SkillStore(data).catalog("controller"),[])

    def test_wrong_known_tool_cannot_move_on_an_uncovered_instruction(self):
        with TemporaryDirectory() as folder:
            data = Path(folder)
            ep = data/"episode"; ep.mkdir()
            (data/"active-run").write_text(str(ep))
            (ep/"view-0002.jpg").write_bytes(b"rgb")
            state = initial("Wash the bottle before delivering it.", 24, ep, "r")
            drive(data,ep,state,lambda:None,Model([]),SkillStore(data),80,
                  lambda ep,cmd:{"ok":True,"result":{}},Router("delivery"))
            self.assertEqual(state["state"],"blocked")
            self.assertEqual(state["decisions"][0]["route"]["tool"],"expert.delivery")
            self.assertFalse(state["decisions"][0]["tool_coverage"]["complete"])
            self.assertEqual([r["command"] for r in state["calls"]],[{"skill":"status"}])

    def test_conjunction_is_host_defined_and_conflicts_are_refused(self):
        # Qwen may retrieve the wrong drawer ending; an independent check distinguishes it.
        result = infer_contract("Leave drawer open and discard carton", None,
                                Model(["B","C"], accepted=[("cleanup","leave-open")]))
        self.assertEqual(result["selected"],"all:cleanup+leave-open")
        self.assertFalse(result["candidates"]["all:drawer+cleanup"]["accepted"])
        self.assertNotIn("all:drawer+leave-open",candidates(["drawer","leave-open"]))
        self.assertNotIn("all:delivery+fetch",candidates(["delivery","fetch"]))
        for response in (["Z"], [], ["A","A"], {"code":"wash(bottle)"}):
            with self.subTest(response=response):
                self.assertIsNone(infer_contract("unknown", None, Model(response))["selected"])

    def test_compare_distinct_endings_before_binding_a_compound_goal(self):
        from unittest.mock import Mock
        model = Model(["B", "C"])
        model.choose_combination = Mock(return_value=("all:cleanup+leave-open", {}))
        result = infer_contract("Leave the drawer open and clean up the carton.", None, model)
        self.assertEqual(result["selected"], "all:cleanup+leave-open")
        self.assertEqual(set(model.choose_combination.call_args.args[1]), {"all:drawer+cleanup", "all:cleanup+leave-open"})

    def test_veto_partial_or_multiple_semantic_matches(self):
        for acceptable in ([], [("delivery",), ("fetch",)]):
            res = infer_contract("Wash the bottle, then deliver it.", None, Model(["A"], accepted=acceptable))
            self.assertIn("delivery",res["candidates"])
            self.assertIsNone(res["selected"])

    def test_built_in_route_with_whole_request_coverage_dispatches_original_tool(self):
        with TemporaryDirectory() as folder:
            data = Path(folder)
            ep = data/"episode"; ep.mkdir()
            (data/"active-run").write_text(str(ep))
            (ep/"view-0002.jpg").write_bytes(b"rgb")
            state = initial("Open the kitchen drawer and close it again.", 24, ep, "r")
            model = Model({"done":"Finished."}, accepted=[("drawer",)])
            reply = lambda ep,cmd: {"ok":True,"result":{"seen":True,"arrived":True,"success":True}}
            drive(data, ep, state, lambda:None, model, SkillStore(data), 80, reply, Router("drawer"))
            self.assertTrue(state["decisions"][0]["tool_coverage"]["complete"])
            self.assertEqual(state["contract_source"],"verified_menu_tool")
            self.assertEqual(state["contract"],"drawer")
            self.assertIn("open_drawer",[r["command"].get("skill") for r in state["calls"]])

    def test_local_reviewer_compares_complete_outcome_and_abstains_on_ties(self):
        from unittest.mock import Mock
        router = Mock()
        router.text_scores.return_value = [1.0, 1.0]
        passed, review = ContractReviewer(router).review("Open and shut it, then fetch a bottle.", ["drawer", "fetch"])
        self.assertFalse(passed)
        self.assertEqual(review["terms"], ["drawer", "fetch"])
        self.assertIn("AND", router.text_scores.call_args.args[0])


if __name__ == "__main__":
    main()
