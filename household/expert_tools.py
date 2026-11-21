"""Trusted household tools and an image-conditioned language router for the tool menu."""
import json
import math
import string
from pathlib import Path
from time import perf_counter

from household.experience import words
from scripts.replay import call as public_call, execute

ROOT = Path(__file__).resolve().parents[1]
# Names identify built-in programs, while the model sees only the independently
# written descriptions below. The expert. namespace cannot collide with drafts.
BENCHMARK_EXPERTS = {
    "delivery": "Kitchen bottle -> BEDROOM DESK. Put it down; finish empty-handed.",
    "drawer": "Kitchen drawer -> CLOSED. Open it for access, then shut it again.",
    "cleanup": "Carton on floor -> INSIDE WASTEBASKET. Pick up and discard.",
    "inventory": "From LIVING ROOM, answer whether the bottle was supported by the bedroom desk. No manipulation.",
    "fetch": "Kitchen bottle -> LIVING ROOM, still HELD in gripper for the user.",
    "leave-open": "Kitchen drawer -> OPEN. Pull it out and withdraw the arm.",
    "revisit": "See bedroom desk -> living room -> return to the SAME DESK with the user.",
    "tidy": "Check bottle already in BEDROOM: if on floor, put on desk; if on desk, leave alone.",
}
EXTENSION_EXPERTS = {
    "fold-shirt": "Bedroom bed -> T-SHIRT FOLDED. Approach the bed, fold the shirt and release it on the mattress.",
}
EXPERTS = {**BENCHMARK_EXPERTS, **EXTENSION_EXPERTS}
SKILL_BEHAVIOR = {
    "fold_shirt": "Call with a free gripper after arriving in the bedroom. The skill locates the hem and shoulder using RGB-D, approaches the bed, folds, releases and verifies the cloth.",
    "settle": "Hold position, then report elapsed time and the held object.",
}

OTHER = {
    "propose": "NEW PROCEDURE. User wants an unlisted outcome or a sequence of different tasks.",
    "inspect": "NEED CLARIFICATION. Object, destination or desired final state cannot be determined.",
}


def expert_catalog():
    return [{"name": "expert."+key, "description": desc, "contract": key} for key, desc in EXPERTS.items()]


def expert_steps(selected):
    """Load the selected plan, including its original sensor-conditioned branches."""
    if selected not in EXPERTS:
        raise ValueError("no built-in program for this selection")
    return json.loads((ROOT / "tasks" / (selected + "-calls.json")).read_text())


def execute_expert(selected, ep, send=public_call):
    return execute(ep, expert_steps(selected), send)


def shortlist_skills(instruction, catalog):
    """Keep the newest offered version per name and fit the single-token router menu."""
    newest = {}
    for item in catalog:
        newest.setdefault(item["name"], item)
    capacity = len(string.ascii_uppercase) - len(EXPERTS) - len(OTHER)
    items = list(newest.values())
    if len(items) <= capacity:
        return items
    query = words(instruction)
    def similarity(item):
        terms = words(" ".join((item["name"], item["description"], item["contract"])))
        return len(query & terms) / max(1, len(query | terms)) ** .5
    return sorted(items, key=similarity, reverse=True)[:capacity]


class ExpertRouter:
    def __init__(self, checkpoint=None, device="cpu", *, observer=None):
        if observer is None:
            from household.visual_desk import DeskObserver
            observer = DeskObserver(checkpoint, device)
        self.observer = observer

    def select(self, instruction, rgb, catalog=(), *, memory=None):
        """Rank one-token tool choices. Inputs are the instruction and public first-person RGB only."""
        from PIL import Image
        if isinstance(rgb, (str, Path)):
            with Image.open(rgb) as source:
                image = source.convert("RGB")
        else:
            image = rgb.convert("RGB")
        options = {**BENCHMARK_EXPERTS, **OTHER, **EXTENSION_EXPERTS}
        # Public registered descriptions can be appended as distractors or callable tools.
        # The default ten labels and their positions stay fixed across all resets.
        for item in shortlist_skills(instruction, catalog):
            key = "registered." + item["name"]
            if key not in options:
                options[key] = item["description"]
        symbols = string.ascii_uppercase[:len(options)]
        table = "\n".join(f"{letter}: {description}" for letter, description in zip(symbols, options.values()))
        question = (
            "Match the user's REQUESTED FINAL STATE to exactly ONE robot tool. The initial picture is where the robot "
            "starts, not where its task must end. Kitchen=place to cook, bedroom=place to sleep, living room=lounge. "
            "Do not choose a tool just because it manipulates the right object. If two required outcomes would need "
            "two different tools, first check whether one learned program already covers both stages. "
            "Choose I when no complete program is listed. Choose J only for missing information.\n"
            + "Request: " + json.dumps(instruction, ensure_ascii=False) + "\nTools:\n" + table
            + "\nWhich one tool satisfies the whole request? Answer with its letter only."
        )
        evidence = "\nEpisode spatial memory (last observed, subject to change): " + json.dumps(memory) if memory else ""
        question += evidence
        start = perf_counter()
        index, scores = self.observer.select(image, question, symbols)
        scores = dict(zip(options, scores))
        first = list(options)[index]
        finalists = [k for k in sorted(scores, key=scores.get, reverse=True) if k not in OTHER][:3]
        finalists.extend(OTHER)
        shortlist = (
            "You are checking whether any of these robot plans actually attains every final condition in the request. "
            "If two separately listed tasks are needed, answer D (new plan). If the request is underspecified, answer E. "
            "A partly matching plan is incorrect.\nUser: " + json.dumps(instruction, ensure_ascii=False) + "\n"
            + "\n".join(f"{letter}. {options[key]}" for letter, key in zip("ABCDE", finalists))
            + "\nWhich plan fulfills the complete instruction? Answer one letter only."
        )
        review = dict(zip(finalists, self.text_scores(shortlist + evidence, "ABCDE")))
        ordered = sorted(review, key=review.get, reverse=True)
        winner, second = ordered[:2]
        # The left-to-right order of two nearly tied motor programs is a weak
        # basis for committing the robot. Defer to synthesis instead. A rejected
        # route never substitutes another motor program in the benchmark.
        tied = winner not in OTHER and second not in OTHER and review[winner] - review[second] < math.log(1.1)
        chosen = "propose" if tied else winner
        return {
            "selected": chosen, "tool": "expert."+chosen if chosen in EXPERTS else chosen.removeprefix("registered."),
            "letter": symbols[list(options).index(chosen)], "scores": scores, "first_selection": first,
            "review_scores": review, "review_winner": winner, "near_tied_programs": tied,
            "elapsed_seconds": perf_counter()-start,
        }

    def select_compatible(self, task, programs, frame, status):
        """Let Qwen choose among programs covering the bound goal, with an explicit abstention."""
        from PIL import Image
        letters = string.ascii_uppercase[:len(programs) + 1]
        options = [f"{letter}. {program['name']} — {program['description']}"
                   for letter, program in zip(letters, programs)]
        options.append(f"{letters[-1]}. No complete applicable program.")
        question = ("Choose a program that performs the user's entire instruction, including later rooms and "
                    "the requested final state. Objects in other rooms are checked after navigation. "
                    "The attached camera view is the starting location. Answer with one letter.\n"
                    + json.dumps({"instruction": task, "held": status.get("held"),
                                  "known_rooms": list(status.get("rooms", {}))}, ensure_ascii=False)
                    + "\n" + "\n".join(options))
        with Image.open(frame) as im:
            index, logits = self.observer.select(im.convert("RGB"), question, letters)
        name = programs[index]["name"] if index < len(programs) else None
        return name, dict(zip(letters, logits))

    def text_scores(self, question, letters):
        import torch
        processor, model = self.observer.processor, self.observer.model
        message = [{"role":"user", "content":[{"type":"text", "text":question}]}]
        prompt = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
        batch = processor(text=[prompt], return_tensors="pt").to(model.device)
        ids = [processor.tokenizer.encode(c, add_special_tokens=False) for c in letters]
        if any(len(i) != 1 for i in ids):
            raise ValueError("option letters must map to individual tokens")
        with torch.inference_mode():
            out = model(**batch, logits_to_keep=1).logits[0, -1, [i[0] for i in ids]].float()
        return out.cpu().tolist()
