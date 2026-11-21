"""Score a single half-fold from synchronized base, gripper and material state."""
import argparse
import json
from pathlib import Path

import numpy as np


def pinch_motion(raw, strips, centers, bed_center, axis, length):
    """A closing jaw must actually carry a hem strip up and toward the shoulders."""
    best_lift = best_travel = 0.
    hand = np.array([r["hand"] for r in raw])
    jaw = np.array([r["jaw_m"] for r in raw])
    indices = np.array([-1 if r["pinch"] is None else r["pinch"] for r in raw])
    changes = np.flatnonzero(indices[1:] != indices[:-1]) + 1
    runs = np.split(np.arange(len(raw)), changes)
    for run in runs:
        first, last = run[0], run[-1]
        strip = indices[first]
        if strip not in (0, 1, 2) or first == 0 or last + 1 == len(raw):
            continue
        if (indices[first-1] != -1 or indices[last+1] != -1 or jaw[first] > .045
                or jaw[last+1] <= .060 or np.linalg.norm(centers[first] - bed_center) >= 1.18):
            continue
        hem = strips[run, strip]
        offset = hem - hand[run]
        if (np.linalg.norm(offset[0]) > .040 or
                np.linalg.norm(offset - offset[0], axis=1).max() > .020):
            continue
        height = hem[:, 2] - hem[0, 2]
        travel = (hem[:, :2] - hem[0, :2]) @ axis
        best_lift = max(best_lift, float(height.max()))
        best_travel = max(best_travel, float(travel[-1]))
        if height.max() > .07 and travel[-1] > length * .45:
            return True, best_lift, best_travel
    return False, best_lift, best_travel


def backtracking(longitudinal):
    """Shortest total wrong-way travel for two plies meeting near the midpoint."""
    segment = np.diff(longitudinal, axis=1)
    middle = segment.shape[1] // 2
    costs = []
    for crease in range(middle - 1, middle + 2):
        for direction in (-1, 1):
            wrong_hem = np.maximum(0., -direction * segment[:, :crease]).sum(axis=1)
            wrong_neck = np.maximum(0., direction * segment[:, crease:]).sum(axis=1)
            costs.append(wrong_hem + wrong_neck)
    return np.min(costs, axis=0)


def score_shirt(ep: Path):
    raw = [json.loads(s) for s in (ep / "shirt-physics.jsonl").read_text().splitlines()]
    poses = [json.loads(s) for s in (ep / "evaluator.jsonl").read_text().splitlines()]
    if len(raw) < 12 or len(poses) != len(raw):
        return {"passed": False, "reason": "incomplete paired physics logs"}
    t = np.array([r["t"] for r in raw])
    if not np.allclose(t, [r["t"] for r in poses], atol=.001, rtol=0) or not np.allclose(np.diff(t), .1, atol=.005):
        return {"passed": False, "reason": "noncontiguous or unmatched physics timestamps"}
    p = np.array([r["strips"] for r in raw])
    start = p[0]
    plane = raw[0]["bed_top"]
    centers = np.array([r["base"][:2] for r in poses])
    axis = start[-1, :2] - start[0, :2]
    length = np.linalg.norm(axis)
    if not length > .1:
        return {"passed": False, "reason": "invalid initial garment span"}
    axis /= length
    bed_center = start[:, :2].mean(axis=0)
    # A composed mission can leave the bedroom after folding. The public log
    # supplies the skill boundary only; cloth geometry is evaluated at mission end.
    actions = ep / "agent.jsonl"
    fold_end = t[-1]
    if actions.exists():
        folds = [a for line in actions.read_text().splitlines()
                 if (a := json.loads(line))["command"].get("skill") == "fold_shirt"]
        if not folds:
            return {"passed": False, "reason": "fold action missing from episode"}
        fold_end = folds[-1]["sim_end"]
    boundary = int(np.argmin(abs(t - fold_end)))
    at_bed = abs(t[boundary] - fold_end) < .006 and np.linalg.norm(centers[boundary] - bed_center) < 1.18
    outside = np.linalg.norm(centers[0] - [-6., .1]) > 3.
    held, lift, travel = pinch_motion(raw[:boundary+1], p[:boundary+1], centers[:boundary+1], bed_center, axis, length)
    last = t >= t[-1] - 1.001
    end = p[last]
    longitudinal = end[:, :, :2] @ axis
    ratios = np.ptp(longitudinal, axis=1) / length
    wrong_way = backtracking(longitudinal)
    strip_length = length / (len(start) - 1)
    separation = np.linalg.norm(end[:, 0, :2] - end[:, -1, :2], axis=1)
    final_motion = np.linalg.norm(np.ptp(end, axis=0), axis=1).max()
    jaw = np.array([r["jaw_m"] for r in raw])
    free = all(r["pinch"] is None for r, selected in zip(raw, last) if selected)
    lo, hi, ylo, yhi = raw[0]["bed_bounds"]
    widths = np.array([.110,.110,.109,.108,.107,.105,.105,.106,.157,.176,.170,.104,.077])
    supported = np.all((end[:, :, 0] > lo) & (end[:, :, 0] < hi) &
                       (end[:, :, 1] - widths > ylo) & (end[:, :, 1] + widths < yhi) &
                       (end[:, :, 2] >= plane - .005) & (end[:, :, 2] < plane + .060))
    pairs = np.linalg.norm(end[:, :5, :2] - end[:, -1:-6:-1, :2], axis=2)
    checks = dict(navigated=bool(outside and at_bed), pinched_and_lifted=held,
                  free_and_settled=bool(free and jaw[last].min() > .060 and final_motion < .012),
                  on_mattress=bool(supported), ends_aligned=bool(separation.max() < .095),
                  layers_aligned=bool(pairs.mean(axis=1).max() < .08),
                  folded_length=bool(ratios.min() > .38 and ratios.max() < .72),
                  single_crease=bool(wrong_way.max() < strip_length))
    return dict(passed=all(checks.values()), checks=checks,
                hem_neck_m=round(float(separation[-1]), 4),
                paired_strip_error_m=round(float(pairs[-1].mean()), 4),
                length_ratio=round(float(ratios[-1]), 4),
                settled_motion_m=round(float(final_motion), 5), max_lift_m=round(lift, 4),
                held_hem_travel_m=round(travel, 4), backtracking_m=round(float(wrong_way.max()), 4),
                duration_s=round(float(t[-1] - t[0]), 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    result = score_shirt(parser.parse_args().episode)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
