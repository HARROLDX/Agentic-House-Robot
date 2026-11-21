"""Score recorded physical trajectories after the policy stops. No commands are sent."""
import argparse
import json
import re
from pathlib import Path
import numpy as np


def jsonlines(path):
    return [json.loads(row) for row in path.read_text().splitlines()] if path.exists() else []


def window(t, end, duration):
    mask = (t >= end-duration-.004) & (t <= end+.004)
    w = t[mask]
    if len(w) < 2 or w[-1]-w[0] < duration-.105 or abs(w[-1]-end) > .105:
        return np.zeros_like(mask)
    return mask


def drawer_endpoints(t, rail, actions):
    opened_at = None
    closed = False
    for a in actions:
        op = a.get("result", {}).get("operation")
        if not a["ok"] or a["command"]["skill"] not in ("open_drawer","close_drawer") or "sim_end" not in a:
            continue
        end = a["sim_end"]
        w = window(t, end, .8)
        if not w.any():
            continue
        if op == "open" and a["command"]["skill"] == "open_drawer" and (rail[w] > .20).all():
            opened_at = end
        if op == "close" and a["command"]["skill"] == "close_drawer" and opened_at is not None and a.get("sim_start",-1) >= opened_at-.005 and (np.abs(rail[w]) < .035).all():
            closed = True
    return opened_at is not None, closed


def classify(rows, actions, desk_bounds):
    lo,hi=desk_bounds
    t=np.asarray([r["t"] for r in rows])
    base=np.asarray([r["base"] for r in rows])
    bottle=np.asarray([r["bottle"] for r in rows])
    carton=np.asarray([r["trash"] for r in rows])
    rail=np.asarray([r["drawer_extension"] for r in rows])
    last=window(t,t[-1],.8)
    def stable(x):
        return bool(last.any() and np.max(np.linalg.norm(x[last]-x[-1],axis=1)) < .025)
    def on_desk(x):
        return (x[:,0]>lo[0]+.03)&(x[:,0]<hi[0]-.03)&(x[:,1]>lo[1]+.03)&(x[:,1]<hi[1]-.03)&(np.abs(x[:,2]-hi[2]-.096)<.045)
    desk=bool(stable(bottle) and np.all(on_desk(bottle[last])))
    def events(skill, **fields):
        return [a for a in actions if a["ok"] and a["command"]["skill"]==skill and all(a["command"].get(k)==v for k,v in fields.items())]
    def released(obj,target):
        return any(a["result"].get("released")==obj and a["result"].get("target")==target and
                   a.get("sim_end",float("inf")) <= t[-1]+.01 for a in events("place",label=target))
    lift=float(np.max(bottle[:,2])-bottle[0,2])
    transported=np.linalg.norm(bottle[-1,:2]-bottle[0,:2])
    opened,closed=drawer_endpoints(t,rail,actions)
    carton_in=False
    if last.any() and all("trash_min" in r for r in rows):
        mins=np.array([r["trash_min"] for r in rows])[last]
        maxs=np.array([r["trash_max"] for r in rows])[last]
        carton_in=bool(stable(carton) and np.all(mins>np.array([3.915,-1.695,.05])-.008) and np.all(maxs<np.array([4.285,-1.305,.44])+.008))
    living=bool(np.linalg.norm(base[-1,:2]-[1.4,.4])<1.6)
    visits=events("navigate_room",room="living")
    visits=[a for a in visits if a["result"].get("arrived")]
    audits=events("relation",subject="bottle",reference="bedroom/desk",predicate="on")
    answer=audits[-1]["result"].get("state") if audits else None
    recall=False
    if visits and audits and living:
        visit=visits[-1]
        evidence=audits[-1]["result"]
        stamps=[evidence.get(k,float("inf")) for k in ("subject_stamp","reference_stamp")]
        recall=bool(max(stamps) <= visit["sim_start"]+.01 and audits[-1]["sim_start"]>=visit["sim_end"]-.005 and
            any(a.get("sim_end",float("inf"))<=visit["sim_start"]+.005 for a in events("watch",labels=[])))
    handoff=False
    if rows and all("hand" in r for r in rows) and last.any():
        hands=np.array([r["hand"] for r in rows])
        handoff=bool(visits and living and events("pick",label="bottle") and transported>2.0 and
                     np.all(np.linalg.norm(hands[last]-bottle[last],axis=1)<.15) and np.all(bottle[last,2]>.55) and
                     any(a["result"].get("held")=="bottle" for a in events("settle")))
    revisit=False
    for arrival in visits:
        idx=int(np.argmin(abs(t-arrival["sim_end"])))
        if np.linalg.norm(base[idx,:2]-[1.4,.4]) >= 1.6:continue
        revisit=any(a.get("sim_start",-1)>=arrival["sim_end"]-.005 and a["result"].get("seen") for a in events("dock",label="bedroom/desk"))
    off_desk=np.maximum(np.maximum(lo[:2]-base[-1,:2],base[-1,:2]-hi[:2]),0.)
    revisit=bool(revisit and np.linalg.norm(off_desk)<1.15 and any(a["result"].get("seen") for a in events("search",label="desk")))
    start_desk=bool(on_desk(bottle[:1])[0])
    tidy=False
    if audits and desk and answer=="consistent":
        if start_desk:
            tidy=bool(audits[0]["result"].get("state")=="consistent" and not any(a["command"]["skill"] in ("pick","place") for a in actions) and np.max(np.linalg.norm(bottle-bottle[0],axis=1))<.035)
        else:
            tidy=bool(audits[0]["result"].get("state")=="contradicted" and events("pick",label="bottle") and released("bottle","desk") and lift>.07 and len(audits)>=2)
    return dict(bottle_delivered=bool(desk and lift>.07 and transported>8 and events("pick",label="bottle") and released("bottle","desk")),
                bottle_lift_m=lift,bottle_final_xyz=bottle[-1].tolist(),bottle_on_bedroom_desk=desk,bottle_stable=stable(bottle),
                drawer_opened=opened,drawer_open_then_closed=bool(closed and last.any() and np.all(abs(rail[last])<.035)),
                drawer_left_open=bool(opened and last.any() and (rail[last]>.20).all() and events("stow")),
                drawer_peak_m=float(max(rail)),drawer_final_m=float(rail[-1]),
                trash_in_bin=bool(carton_in and events("pick",label="cardboard box") and released("cardboard box","green wastebasket") and max(carton[:,2])>.45),
                trash_peak_m=float(max(carton[:,2])), inventory_answer=answer,inventory_truth=desk,
                inventory_answer_correct=bool(recall and stable(bottle) and answer==("consistent" if desk else "contradicted")),
                bottle_brought_to_living=handoff,desk_revisited=revisit,conditional_tidy=tidy,
                initially_on_desk=start_desk,sim_seconds=float(t[-1]-t[0]))


def score(data,episode):
    from pxr import Usd,UsdGeom
    scene=Usd.Stage.Open(str(data/"assets/house.usdc"))
    cache=UsdGeom.BBoxCache(0,["default","render","proxy"])
    bounds=cache.ComputeWorldBound(scene.GetPrimAtPath("/House/ReadingDesk_01_001")).ComputeAlignedRange()
    rows=jsonlines(episode/"evaluator.jsonl")
    if not rows:raise ValueError("no simulated physics samples")
    artifact=classify(rows,jsonlines(episode/"agent.jsonl"),(np.array(bounds.GetMin()),np.array(bounds.GetMax())))
    pairs=[(int(a),int(b)) for a,b in re.findall(r"ICP_LOOP_ACCEPTED (\d+) (\d+)",(episode/"slam.log").read_text(errors="replace")) if int(b)-int(a)>=30]
    artifact.update(accepted_loop_factors=len(pairs),unique_loop_pairs=len(set(pairs)))
    (episode/"acceptance.json").write_text(json.dumps(artifact,indent=2))
    return artifact


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("episode",type=Path)
    a=p.parse_args()
    print(json.dumps(score(a.data,a.episode),indent=2))
