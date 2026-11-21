"""Apply a measured support precondition when asked to put an item on a surface if needed."""


def decide_support(proposal, state):
    required = {"consistent": "leave", "contradicted": "move", "unknown": "inspect"}
    if proposal not in ("leave", "move", "inspect"):
        raise ValueError("proposal must be leave, move or inspect")
    action = "inspect" if proposal == "inspect" else required[state]
    return {"proposed": proposal, "selected": action, "overridden": action != proposal}
