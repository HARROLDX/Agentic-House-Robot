"""A draft can be proposed during an episode without disturbing that episode."""
import json
import os
from tempfile import NamedTemporaryFile

from household.skill_paths import library_dir
from household.skill_programs import fingerprint
from household.skill_validation import check_contract


def stage(data, program, contract):
    check_contract(program, contract, data=data)
    item = {"contract": contract, "program": program}
    key = fingerprint(item)
    directory = library_dir(data) / "drafts"
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=directory, delete=False) as tmp:
        json.dump(item, tmp, indent=2)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, directory / (key + ".json"))
    return key


def read_draft(data, key):
    if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("invalid draft identifier")
    path = library_dir(data) / "drafts" / (key + ".json")
    item = json.loads(path.read_text())
    if fingerprint(item) != key:
        raise ValueError("draft content differs from identifier")
    return item
