"""Execute a frozen skill plan using only replies from the robot's public socket."""
import argparse
import json
import os
from pathlib import Path
from household.skill_programs import action_succeeded
from household.wire import connect, receive, send


def call(ep, command):
    with connect(ep/"agent.sock") as sock:
        sock.settimeout(1200)
        send(sock, command=json.dumps(command))
        reply = json.loads(str(receive(sock)["result"]))
    print(json.dumps({"command": command, **reply}), flush=True)
    return reply


def execute(ep, steps, send_call=call):
    relation_state = None
    for step in steps:
        if "when" in step:
            if relation_state == step["when"] and not execute(ep, step["then"], send_call):
                return False
            continue
        reply = send_call(ep, step)
        result = reply.get("result", {})
        if step["skill"] == "search" and reply["ok"] and not result["seen"] and result.get("allow_memory_fallback", True):
            known = send_call(ep, {"skill": "status"}).get("result", {}).get("objects", {})
            if step["label"] in known:
                reply = send_call(ep, {"skill": "dock", "label": step["label"]})
                result = reply.get("result", {})
        if not reply["ok"] or not action_succeeded(step, result):
            return False
        if step["skill"] == "relation":
            relation_state = result["state"]
            if relation_state == "unknown":
                return False
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("commands", type=Path)
    args = parser.parse_args()
    data = Path(os.environ.get("HOUSE_DATA", "/media/msc-auto/HDD/Harroldx/household_moma"))
    episode = Path((data/"active-run").read_text().strip())
    raise SystemExit(0 if execute(episode, json.loads(args.commands.read_text())) else 1)
