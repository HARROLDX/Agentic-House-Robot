"""A novice program cannot use actuator capabilities outside its declared test."""
import json
import tempfile
import unittest
from pathlib import Path

from household.skill_queue import read_draft, stage
from household.skill_validation import GUIDE, check_contract, contract_terms


class ContractTest(unittest.TestCase):
    def setUp(self):
        self.src = json.loads((Path(__file__).resolve().parents[1] / "tasks/generated/conditional_guide.json").read_text())

    def test_read_only_contract_forbids_grasp_in_branch(self):
        self.src["steps"][-2]["then"].append({"skill": "pick", "label": "bottle"})
        with self.assertRaises(ValueError):
            check_contract(self.src, GUIDE)
        check_contract(self.src, "all:inventory+delivery")
        with self.assertRaises(ValueError):
            contract_terms("all:inventory+shell")

    def test_staged_file_is_content_addressed(self):
        with tempfile.TemporaryDirectory() as d:
            data = Path(d)
            key = stage(data, self.src, GUIDE)
            self.assertEqual(read_draft(data, key)["program"], self.src)
            draft = data / "skill-library/drafts" / (key + ".json")
            draft.write_text("{}")
            with self.assertRaises(ValueError):
                read_draft(data, key)


if __name__ == "__main__":
    unittest.main()
