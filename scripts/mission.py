"""Own a simulated mission, including validation of a skill proposed before the first motion."""
import argparse
import json
import os
import secrets
import subprocess
import sys
from pathlib import Path

from household.public_outcome import COMPLETED_STATES
from household.skill_queue import read_draft
from household.skill_validation import ROOT, sandbox


def run_agent(data, env, args):
    proc = subprocess.Popen([sys.executable, "-m", "scripts.agent_loop", *args], cwd=ROOT,
                            env=env, stdout=subprocess.PIPE, text=True)
    session = None
    for line in proc.stdout:
        print(line, end="", flush=True)
        try:
            session = json.loads(line).get("session", session)
        except (ValueError, AttributeError):
            pass
    proc.wait()
    if not session:
        raise RuntimeError("planner did not create a session")
    state = json.loads((data / "agent-sessions" / (session + ".json")).read_text())
    if state["state"] == "running" or proc.returncode not in (0, 1):
        raise RuntimeError(f"planner interrupted in session {session} (exit {proc.returncode})")
    return session, state


def start_world(data, env, spawn):
    from scripts.agent_loop import controller_lock
    with controller_lock(data):
        if subprocess.check_output(["docker","ps","-q","--filter","label=household.role=sim"]).strip():
            raise RuntimeError("another simulation is active; use robotctl agent in an existing mission")
        subprocess.run(["bash", "scripts/demo.sh", "--spawn", *map(str, spawn)], cwd=ROOT, env=env, check=True)
        return Path((data / "active-run").read_text().strip())


def stop_world(data, env, owned):
    from scripts.agent_loop import controller_lock
    with controller_lock(data):
        if Path((data / "active-run").read_text().strip()) != owned:
            raise RuntimeError("mission lost ownership of the active simulator")
        subprocess.run(["bash", "scripts/stop.sh"], cwd=ROOT, env=env, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True)
    p.add_argument("--contract", help="optional host test; a newly proposed procedure can bind matching existing tests")
    p.add_argument("--spawn", nargs=3, type=float, default=[2.5, -.2, 0.])
    p.add_argument("--scenario", choices=("standard", "desk", "floor", "shirt"), default="standard")
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    data = Path(os.environ["HOUSE_DATA"])
    env = dict(os.environ, HOUSE_DATA=str(data), HOUSE_SCENE_SEED=str(secrets.randbelow(2**31-1)),
               HOUSE_SCENARIO=a.scenario, PYTHONPATH=os.pathsep.join(filter(None, (str(ROOT), os.environ.get("HOUSE_PLANNER_DEPS")))))
    owned = start_world(data, env, a.spawn)
    preserve = False
    try:
        args = ["--task", a.task, "--device", a.device]
        if a.contract:
            args.extend(["--contract", a.contract])
        session, state = run_agent(data, env, args)
        if state["state"] == "awaiting_confirmation":
            preserve = True
            return 0
        if state["state"] != "awaiting_validation":
            return 0 if state["state"] in COMPLETED_STATES else 1
        key = state["pending"]["id"]
        # The shared GPU runs one world at a time. A changed scene must
        # stay alive. A pristine mission can be recreated from its seed.
        pristine = all(row["command"] in ({"skill":"status"}, {"verify_desk":True})
                       or "locate" in row["command"] for row in state["calls"])
        if not pristine:
            preserve = True
            print(json.dumps({"state":"validation_queued", "draft":key, "episode_preserved":str(owned),
                              "session":session}), flush=True)
            return 0
        item = read_draft(data, key)
        if item["contract"] != state["contract"]:
            raise RuntimeError("validation handoff differs from the bound mission contract")
        stop_world(data, env, owned)
        owned = None
        receipt = sandbox(data, item["program"], item["contract"])
        if not receipt["registered"]:
            print(json.dumps({"state":"validation_failed", "draft":key}), flush=True)
            return 1
        owned = start_world(data, env, a.spawn)
        _, state = run_agent(data, env, ["--resume", session, "--device", a.device])
        return 0 if state["state"] in COMPLETED_STATES else 1
    finally:
        if owned and not preserve:
            stop_world(data, env, owned)


if __name__ == "__main__":
    raise SystemExit(main())
