"""Load only coarse room centers (map-frame meters) at the start of an episode."""
import argparse
import json
import math
from pathlib import Path

from household.skill_programs import valid_value


def read_room_priors(path):
    rooms = json.loads(path.read_text())
    if not isinstance(rooms, dict):
        raise ValueError("room priors must be a JSON object mapping room names to [x, y]")
    for name, center in rooms.items():
        if (not valid_value("room", name) or not isinstance(center, list) or len(center) != 2
                or not all(type(v) in (int, float) and math.isfinite(v) for v in center)):
            raise ValueError(f"invalid room name or center: {name!r}")
    return rooms


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.write_text(json.dumps(read_room_priors(args.source)))
