"""Accept new instructions while keeping the same world and spatial history."""
import argparse
import json
import os
from pathlib import Path

from scripts.mission import run_agent


def run_turn(data, env, task, device, prior, *, stepwise=False):
    args = ["--task", task, "--device", device, "--compose-on-miss"]
    if stepwise:
        args.append("--stepwise")
    turn_env = dict(env, HOUSE_PRIOR_TURNS=json.dumps(prior[-4:], ensure_ascii=False))
    turn_env.pop("HOUSE_TEACHER_SOCKET", None)
    turn_env.pop("HOUSE_TEACHER_EVIDENCE", None)
    session, state = run_agent(data, turn_env, args)
    prior.append({"request": task, "report": state.get("report"), "state": state["state"]})
    return session, state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--stepwise", action="store_true", help="select actions directly on every instruction")
    args = parser.parse_args()
    data = Path(os.environ["HOUSE_DATA"])
    episode = (data / "active-run").read_text().strip()
    prior = []
    while True:
        try:
            task = input("Fetch > ").strip()
        except EOFError:
            return
        if not task:
            continue
        if (data / "active-run").read_text().strip() != episode:
            raise RuntimeError("The active world changed; start a new conversation.")
        session, state = run_turn(data, os.environ, task, args.device, prior, stepwise=args.stepwise)
        print(state.get("report") or state["state"], flush=True)
        if state["state"] in ("awaiting_confirmation", "awaiting_validation"):
            print(f"Paused at {state['state']}; session {session}", flush=True)
            return


if __name__ == "__main__":
    main()
