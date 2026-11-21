"""Retrieve compact, public action examples from prior verified episodes."""
import json
import os
import re
from tempfile import NamedTemporaryFile

from household.skill_paths import library_dir
from household.skill_programs import fingerprint


def words(text):
    # English skill and object names are retained alongside any original instructions.
    text += " " + " ".join(english for chinese, english in (("瓶","bottle"),("卧室","bedroom"),
              ("书桌","desk"),("厨房","kitchen"),("客厅","living"),("抽屉","drawer"),("纸盒","carton"),
              ("垃圾桶","wastebasket"),("报告","report"),("告诉","report"),("带","guide"),("回","return"))
              if chinese in text)
    return {w for w in re.findall(r"[a-z]+|[\u4e00-\u9fff]", text.lower()) if w not in
            {"the", "in", "on", "and", "if", "to", "a", "it", "from", "of", "at", "was", "is"}}


def retrieve(data, task, limit=3):
    query = words(task)
    candidates = []
    for path in sorted((library_dir(data) / "experience").glob("*.json")):
        item = json.loads(path.read_text())
        if fingerprint(item) != path.stem:
            continue
        text = item["instruction"] + " " + " ".join(str(c.get(k, "")) for c in item["steps"]
                                                      for k in ("skill", "label", "room", "subject", "reference"))
        terms = words(text)
        common = len(query & terms)
        if common:
            score = common / max(1, len(query | terms)) ** .5
            candidates.append((score, path.stem, item))
    selected, seen = [], set()
    for _, key, item in sorted(candidates, key=lambda v: (-v[0], v[1])):
        if item["instruction"] in seen:
            continue
        seen.add(item["instruction"])
        selected.append({"experience_id": key, **item})
        if len(selected) == limit:
            break
    return selected


def remember(data, instruction, steps):
    item = {"instruction": instruction, "steps": steps}
    key = fingerprint(item)
    directory = library_dir(data) / "experience"
    directory.mkdir(exist_ok=True, parents=True)
    # Immutable examples. A temporary sibling and atomic rename keep readers from
    # seeing a partial write when multiple simulation clients finish together.
    with NamedTemporaryFile("w", dir=directory, delete=False) as f:
        json.dump(item, f); tmp = f.name
    os.replace(tmp, directory / (key + ".json"))
    return key
