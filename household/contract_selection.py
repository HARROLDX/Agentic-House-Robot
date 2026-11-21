"""Bind a requested new skill to checks owned by the simulator, before writing its code."""
import json
from itertools import combinations
import string

from household.expert_tools import BENCHMARK_EXPERTS, EXTENSION_EXPERTS
from household.skill_validation import CONTRACT_TEXT, GUIDE, contract_terms

# These are descriptions of existing tests. The selector cannot add tests or change their pass conditions.
OUTCOMES = {**BENCHMARK_EXPERTS, GUIDE: CONTRACT_TEXT[GUIDE], **EXTENSION_EXPERTS, **CONTRACT_TEXT}
# Inferred conjunctions are limited to independently scored state changes on different objects.
# Room-terminal and conditional tasks have interactions that a conjunction does not generally test.
FAMILIES = {"drawer": "drawer", "leave-open": "drawer", "cleanup": "carton", "fetch": "bottle", "delivery": "bottle"}


def candidates(terms):
    """Only host tests and compatible intersections of tests may be proposed."""
    out = {}
    for size in range(1, len(terms) + 1):
        for subset in combinations(terms, size):
            if len(subset) > 1 and (any(k not in FAMILIES for k in subset) or
                                    len({FAMILIES[k] for k in subset}) != len(subset)):
                continue
            name = subset[0] if len(subset) == 1 else "all:" + "+".join(subset)
            contract_terms(name)
            out[name] = subset
    return out


# Whole-instruction descriptions for the local coverage review.
DESCRIPTION = {
    **CONTRACT_TEXT,
    "fold-shirt": "Go to the bedroom, fold the T-shirt on the bed and leave it folded there.",
    "delivery": "Take the kitchen bottle to the bedroom desk and put it down there.",
    "drawer": "Open the kitchen drawer and then close it again.",
    "cleanup": "Pick up the floor carton and put it in the wastebasket.",
    "inventory": "From the living room, report whether the bottle was on the bedroom desk.",
    "fetch": "Bring the kitchen bottle to the living room and keep holding it in the gripper.",
    "leave-open": "The final state is an open kitchen drawer with the gripper released and the arm withdrawn.",
    "revisit": "Inspect the bedroom desk, visit the living room, then guide the visitor back to the same desk.",
    "tidy": "Inspect the bedroom bottle. Move it from the floor to the desk if needed; leave it alone if already on the desk.",
    GUIDE: "Check the bedroom desk and bottle. From the living room, report whether the bottle was on the desk. "
           "Only if the bottle was there, guide the visitor back to that same desk. Otherwise stay in the living room.",
}


class ContractReviewer:
    """Reuse the local planner's text head to check whole-instruction coverage."""
    def __init__(self, router):
        self.router = router

    def review(self, task, terms):
        outcome = [DESCRIPTION[term] for term in terms]
        prompt = ("Does the offered procedure fulfill the entire request, including order, destination, "
                  "holding versus release, and conditions, without extra actions? "
                  "A = yes. B = partial, different or unclear. Answer with one letter.\n"
                  + json.dumps({"request": task, "procedure": " AND ".join(outcome)}, ensure_ascii=False))
        if len(terms) > 1:
            prompt = ("Compare the requested outcomes with the complete list of outcomes the robot would achieve. "
                      "Each item in the list is part of ONE combined program. Answer A if all requested object "
                      "states match and none are missing or contradicted. Ordinary approach, grasp and arm "
                      "withdrawal are implementation details. Answer B if something requested is untested, "
                      "or if the list changes an additional object or the final destination. "
                      "An explicitly ordered task requires a test of that order. Answer A or B.\n"
                      + json.dumps({"request": task, "combined_outcomes_AND": outcome}, ensure_ascii=False))
        yes, no = self.router.text_scores(prompt, "AB")
        return yes > no, {"terms": list(terms), "yes_logit": yes, "no_logit": no}


    def choose_combination(self, task, options):
        labels = string.ascii_uppercase[:len(options) + 1]
        names = list(options)
        lines = [f"{letter}. " + " AND ".join(DESCRIPTION[t] for t in options[name])
                 for letter, name in zip(labels, names)]
        lines.append(f"{labels[-1]}. None covers the whole request, or it requires an untested order.")
        prompt = ("Which complete set of final states does the request specify? Compare all objects and endings. "
                  "Choose the final option if any requested outcome is missing or any additional outcome is "
                  "imposed. Answer with a single letter.\nRequest: " + json.dumps(task, ensure_ascii=False)
                  + "\n" + "\n".join(lines))
        scores = self.router.text_scores(prompt, labels)
        index = max(range(len(scores)), key=scores.__getitem__)
        return (names[index] if index < len(names) else None), dict(zip(labels, scores))


def infer_contract(task, frame, model):
    keys = list(OUTCOMES)
    labels = dict(zip(string.ascii_uppercase, keys))
    question = (
        "Read the user's instruction. Select tests for the stated goals, independent of which room the robot "
        "starts in. If the user asks for X and Y, include the label for X and the label for Y. "
        "Identify the smallest set of listed tests "
        "that verifies EVERYTHING the user requests. Select a single conditional test if it includes both the "
        "yes and no cases. Independent tests can be combined when both final states are requested. Their "
        "conjunction cannot test an ordering of two separate jobs or imply an additional action. "
        "If the request is ambiguous, a capability is missing, or one clause has no test, return []. "
        'Reply only with a JSON array of uppercase letters, such as ["B"] or ["C","D"].\nTests:\n'
        + "\n".join(f"{letter}. {OUTCOMES[key]}" for letter, key in labels.items())
        + "\nRequest: " + json.dumps(task, ensure_ascii=False))
    raw = model.choose(question, None, 40)
    result = dict(raw=raw, selected=None, candidates={})
    try:
        letters = json.loads(raw.strip())
        if not isinstance(letters, list) or not 1 <= len(letters) <= 4 or len(set(letters)) != len(letters):
            raise ValueError
        terms = [labels[letter] for letter in letters]
    except (TypeError, ValueError, KeyError):
        return dict(result, reason="No trusted tests could be identified for this request.")
    # Compare alternate endings of the proposed jobs (e.g., holding vs. depositing a bottle).
    # Each combination must cover the full request, and ambiguous matches fail closed.
    families = {FAMILIES[t] for t in terms if t in FAMILIES}
    alternatives = [key for key in OUTCOMES if key in terms or FAMILIES.get(key) in families]
    proposed = candidates(alternatives)
    accepted = []
    for name, subset in proposed.items():
        passed, reviews = model.reviewer.review(task, subset)
        result["candidates"][name] = dict(accepted=passed, reviews=reviews)
        if passed:
            accepted.append(name)
    if not accepted and len(terms) > 1 and len(families) == len(terms):
        matching = {name: subset for name, subset in proposed.items()
                    if len(subset) == len(terms) and {FAMILIES[t] for t in subset} == families}
        if matching:
            selected, scores = model.reviewer.choose_combination(task, matching)
            result["combination_review"] = {"options": list(matching), "scores": scores}
            if selected:
                accepted.append(selected)
    if len(accepted) != 1:
        return dict(result, reason="No unique set of tests confidently covers the entire request.")
    return dict(result, selected=accepted[0])
