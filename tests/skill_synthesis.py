"""An unconditional return must fail even when its individual motion calls are legal."""
import json
import unittest
from pathlib import Path
from household.skill_preflight import compose_from_examples, guide_counterexamples


class SkillSynthesisTest(unittest.TestCase):
    def test_branch_discovery_from_two_different_episodes(self):
        root=Path(__file__).resolve().parents[1] / "tasks"
        episodes=[{"experience_id":name, "steps":json.loads((root / (name+"-calls.json")).read_text())}
                  for name in ("revisit","inventory")]
        broken={"name":"always_return","description":"Return to the desk in all cases.",
                "steps":episodes[1]["steps"]+episodes[0]["steps"][5:]}
        self.assertTrue(guide_counterexamples(broken))
        program, provenance = compose_from_examples(episodes, guide_counterexamples, "learned_guide", "An observed conditional return.")
        self.assertIsNotNone(program)
        self.assertEqual(guide_counterexamples(program), [])
        self.assertEqual(provenance["prefix"]["experience_id"], "inventory")
        self.assertEqual(provenance["suffix"]["experience_id"], "revisit")
        self.assertEqual(provenance["when"], "consistent")
        detour = {"when":"contradicted", "then":[{"skill":"navigate_room","room":"bedroom"},
                                                {"skill":"navigate_room","room":"living"}]}
        self.assertTrue(guide_counterexamples({**program, "steps":program["steps"]+[detour]}))
        missing,_=compose_from_examples(episodes[:1], guide_counterexamples, "no_query", "No observations for evidence.")
        self.assertIsNone(missing)


if __name__ == "__main__":
    unittest.main()
