"""Find counterexamples to the conditional guide request before spending simulator time."""
from household.skill_programs import run_program


def guide_counterexamples(program):
    errors = []
    for support in ("consistent", "contradicted"):
        room = "bedroom"
        watching = ["desk", "bottle"]
        report_in_living = False
        saw = set()
        returned = False
        moved_after_report = False

        def mock(command):
            nonlocal room, watching, report_in_living, returned, moved_after_report
            op = command["skill"]
            moved_after_report |= report_in_living and op in ("navigate_room", "dock")
            result = {}
            if op == "watch":
                watching = command["labels"]
            elif op in ("inspect", "search"):
                if room == "bedroom":
                    saw.add(command["label"])
                result["seen"] = True
            elif op == "navigate_room":
                room = command["room"]
            elif op == "dock" and command["label"] == "bedroom/desk":
                returned |= room == "bedroom" and report_in_living
                result["seen"] = True
            elif op == "relation":
                report_in_living |= (command["subject"] == "bottle" and command["reference"] == "bedroom/desk"
                                     and room == "living" and not watching and saw >= {"desk", "bottle"})
                result["state"] = support
            return {"ok":True, "result":result}

        run_program(program, mock)
        if not report_in_living:
            errors.append("Both starts require the bottle/desk report from the living room using observations "
                          "retained from the bedroom with passive monitoring disabled before departure.")
        if support == "contradicted" and (room != "living" or moved_after_report):
            errors.append("When the bottle was off the desk, the trace leaves the living room; the visitor asked to stay.")
        if support == "consistent" and not returned:
            errors.append("When the bottle was on the desk, the trace must guide the visitor back to the observed desk after the report.")
    return list(dict.fromkeys(errors))


def compose_from_examples(examples, check, name, description):
    """Search one relation branch over demonstrated fragments under a supplied test.

    Prefixes end at an observed relation; suffixes are contiguous recorded calls.
    The test receives the candidate source and no simulator state. An accepted
    symbolic candidate still has to pass fresh, independently scored physics.
    """
    prefixes = []
    suffixes = []
    for i, item in enumerate(examples):
        actions = item["steps"]
        for j, step in enumerate(actions):
            if step["skill"] == "relation":
                prefixes.append((i, j, actions[:j+1]))
        for first in range(len(actions)):
            for last in range(first, len(actions)):
                suffixes.append((i, first, last, actions[first:last+1]))
    # Prefer short additions, breaking ties by retrieval rank and recorded order.
    suffixes.sort(key=lambda v: (len(v[3]), v[0], v[1]))
    checked = 0
    for e, end, prefix in prefixes:
        for f, start, stop, suffix in suffixes:
            if len(prefix) + len(suffix) + 1 > 24:
                continue
            for state in ("consistent", "contradicted"):
                steps = prefix + [{"when":state, "then": suffix}, {"skill":"settle"}]
                program = {"name":name, "description":description[:280], "steps":steps}
                checked += 1
                if not check(program):
                    return program, {"strategy":"validated search over retrieved action spans",
                        "prefix":{"experience_id":examples[e]["experience_id"],"first":0,"last":end},
                        "suffix":{"experience_id":examples[f]["experience_id"],"first":start,"last":stop},
                        "when":state, "candidates_tested":checked}
    return None, {"strategy":"retrieved action span search", "candidates_tested":checked}
