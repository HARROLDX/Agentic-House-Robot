"""Matched range predictions at distance milestones after an unobstructed desk audit."""
import argparse,json
from pathlib import Path
import numpy as np
from household.navigation import Mapping,act

def probe(ep,prior):
    rows=[json.loads(l) for l in (ep/"evaluator.jsonl").read_text().splitlines()]
    obs=[json.loads(l) for l in (ep/"observations.jsonl").read_text().splitlines()]
    anchor=next(o for o in reversed(obs) if o["label"]=="bottle" and not o["passive"])
    t0=anchor["stamp"]
    with np.load(ep/"state.npz",allow_pickle=False) as s:
        m=Mapping(prior)
        m.raw=dict(zip(s["times"],s["poses"]))
        m.corrections=dict(zip(s["ctimes"],s["corrections"]))
    odom=Mapping(prior)
    odom.raw=m.raw
    raw_obj=act(odom.base(t0),np.asarray(anchor["base"]))[:2]
    obj=act(m.base(t0),np.asarray(anchor["base"]))[:2]
    frozen=np.linalg.norm(anchor["base"][:2])
    times=np.array(sorted(m.raw))
    gt_t=np.array([r["t"] for r in rows])
    gt_b=np.array([r["base"][:2] for r in rows])
    gt_o=np.array([r["bottle"][:2] for r in rows])
    i0=np.argmin(abs(gt_t-t0))
    travel=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(gt_b[i0:],axis=0),axis=1))]
    result=[]
    for distance in (1,2,3,4,5,6):
        if travel[-1]<distance:break
        i=i0+np.searchsorted(travel,distance)
        t=times[np.argmin(abs(times-gt_t[i]))]
        if abs(t-gt_t[i])>.13:raise ValueError("unmatched odometry timestamp")
        truth=np.linalg.norm(gt_b[i]-gt_o[i])
        pred=np.linalg.norm(m.base(t)[:2,3]-obj)
        raw_range=np.linalg.norm(odom.base(t)[:2,3]-raw_obj)
        result.append(dict(odom_abs_error_m=float(abs(raw_range-truth)),travel_m=distance,t=float(t),range_m=float(truth),
             anchored_abs_error_m=float(abs(pred-truth)),frozen_abs_error_m=float(abs(frozen-truth))))
    return {"episode":ep.name,"observation_stamp":t0,"milestones":result,"paired":len(result),
            "purpose":"retrospective final-graph range diagnostic; one trajectory, correlated probes"}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("episode",type=Path);p.add_argument("--prior",nargs=3,type=float,required=True)
    a=p.parse_args()
    out=probe(a.episode,a.prior)
    (a.episode/"memory-probe.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(out))
