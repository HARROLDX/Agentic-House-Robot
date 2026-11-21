"""Sensor-only snapshot before a bedroom decision or prior to leaving the room."""
import numpy as np
from scripts.evaluate import jsonlines
from household.navigation import Mapping
from household.spatial import relation


class SameFrame:
    def base(self,stamp):
        return np.eye(4)


def snapshot(ep,prior):
    actions=jsonlines(ep/"agent.jsonl")
    kept=[]
    for a in actions:
        kept.append(a)
        cmd=a["command"]
        if cmd["skill"]=="relation" or (cmd["skill"]=="watch" and cmd["labels"]==[]):break
    cut=kept[-1]["sim_end"]
    observations=[o for o in jsonlines(ep/"observations.jsonl") if o["stamp"]<=cut+.001]
    obj=next((o for o in reversed(observations) if o["label"]=="bottle"),None)
    # The controller uses a room-qualified reference and an unqualified subject.
    desk=next((o for o in reversed(observations) if o["label"]=="desk" and o["room_hint"]=="bedroom"),None)
    frames=[a["result"]["latest_view"] for a in kept if a["command"]["skill"]=="look" and a["ok"]][:1]
    frames.extend(f'view-{r["frame"]:04d}.jpg' for r in (desk,obj) if r)
    states={"room_cooccurrence":"unknown","unaligned":"unknown","odometry":"unknown","graph":"unknown"}
    details={}
    if obj and desk:
        with np.load(ep/"state.npz",allow_pickle=False) as s:
            raw=Mapping(prior);raw.raw=dict(zip(s["times"],s["poses"]))
            graph=Mapping(prior);graph.raw=raw.raw;graph.corrections=dict(zip(s["ctimes"],s["corrections"]))
        states["room_cooccurrence"]="consistent" if obj["room_hint"]==desk["room_hint"] else "contradicted"
        for k,m in (("unaligned",SameFrame()),("odometry",raw),("graph",graph)):
            result=relation(m,obj,desk,"on");states[k]=result["state"]
            if k=="graph":details=result
    q=next((a for a in actions if a["command"]["skill"]=="relation"),None)
    return dict(cut=cut,frames=list(dict.fromkeys(frames)) or ["view-0001.jpg"],
                stamps=[r["stamp"] if r else None for r in (obj,desk)],
                paired=bool(obj and desk),reached_query=bool(q),states=states,details=details,
                live=q.get("result",{}).get("state","unknown") if q else "unknown")
