"""Send one observation-driven skill call to the running simulated robot."""
import json
import os
import sys
from pathlib import Path

from household.wire import connect, receive, send


def main():
    root = Path(os.environ.get("HOUSE_DATA", "/media/msc-auto/HDD/Harroldx/household_moma"))
    command = json.loads(sys.argv[1])
    try:
        episode = Path((root / "active-run").read_text().strip())
        socket = connect(episode / "agent.sock")
    except (FileNotFoundError, ConnectionRefusedError):
        print(json.dumps({"ok": False, "error": "Robot service is offline. Run ./robotctl start."}))
        return 1

    with socket:
        socket.settimeout(None)
        send(socket, command=json.dumps(command))
        reply = json.loads(str(receive(socket)["result"]))
    print(json.dumps(reply, ensure_ascii=False))
    return 0 if reply["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
