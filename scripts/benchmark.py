"""Run the preregistered single-GPU, fresh-process evaluation on the simulation host."""
import argparse
import fcntl
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from scripts.evaluate import score

ROOT=Path(__file__).resolve().parents[1]
DATA=Path(os.environ.get("HOUSE_DATA","/media/msc-auto/HDD/Harroldx/household_moma"))
METRICS={"delivery":"bottle_delivered","drawer":"drawer_open_then_closed","cleanup":"trash_in_bin",
         "inventory":"inventory_answer_correct","fetch":"bottle_brought_to_living","leave-open":"drawer_left_open",
         "revisit":"desk_revisited","tidy":"conditional_tidy"}


def manifest(repeats):
    plan=[]
    for i in range(repeats):
        tasks=list(METRICS)
        random.Random(719+i).shuffle(tasks)
        for task in tasks:
            seed=192100+list(METRICS).index(task)*100+i
            rng=random.Random(seed)
            scenario="standard"
            if task in ("drawer","leave-open"):center=(5.58,-3.6,0)
            elif task in ("tidy","inventory","revisit"):
                center=(-7.76,.85,2.40)
                scenario=("desk" if i%2==0 else "floor") if task!="revisit" else "standard"
            elif task in ("delivery","fetch") and i%2==0:center=(5.12,.50,.55)
            else:center=(2.5,-.2,0)
            spawn=[round(x+rng.uniform(-radius,radius),5) for x,radius in zip(center,(.07,.07,.08))]
            plan.append(dict(task=task,seed=seed,scenario=scenario,spawn=spawn,replicate=i+1))
    return plan


def write(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2)+"\n")
    tmp.replace(path)


def active():
    path=DATA/"active-run"
    return path.read_text().strip() if path.exists() else ""


def run_study(out,repeats):
    revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    paths=["household","perception","sim","slam","planner","tasks","scripts","robotctl"]
    hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
            for name in subprocess.check_output(["git","ls-files","--",*paths],text=True).splitlines()}
    audit=dict(revision=revision,controller_sha256=hashes,trials=manifest(repeats))
    mf=out/"manifest.json"
    if mf.exists() and json.loads(mf.read_text())!=audit:raise RuntimeError("manifest or controller changed")
    write(mf,audit)
    print("FROZEN",revision,"episodes",len(audit["trials"]),flush=True)
    for i,trial in enumerate(audit["trials"],1):
        name=f'{i:03d}-{trial["task"]}-{trial["seed"]}'
        record=out/(name+".json")
        if record.exists():continue
        env={**os.environ,"HOUSE_DATA":str(DATA),"HOUSE_SCENE_SEED":str(trial["seed"]),
             "HOUSE_SCENARIO":trial["scenario"],"PYTHONPATH":str(ROOT)}
        print("START",name,time.strftime("%F %T"),flush=True)
        before=active()
        existing=subprocess.check_output(["docker","ps","-q","--filter",f"label=household.project={ROOT}"],text=True).strip()
        if existing:raise RuntimeError("project services already active; refusing to reuse or stop another episode")
        with (out/(name+".log")).open("a") as log:
            start=subprocess.run(["bash","scripts/demo.sh","--spawn",*map(str,trial["spawn"])],env=env,stdout=log,stderr=log)
            ep=active()
            if start.returncode or ep==before:
                if ep and ep!=before:subprocess.run(["bash","scripts/stop.sh"],env=env,stdout=log,stderr=log,check=True)
                raise RuntimeError(f"startup failed before policy execution: {name}; inspect its log and resume")
            result=dict(**trial,id=name,episode=Path(ep).name)
            try:
                proc=subprocess.run([sys.executable,"scripts/replay.py","tasks/"+trial["task"]+"-calls.json"],
                                    env=env,stdout=log,stderr=log)
                result["policy_exit"]=proc.returncode
                result["score"]=score(DATA,Path(ep))
                result["success"]=result["score"][METRICS[trial["task"]]]
                write(record,result)
            finally:
                subprocess.run(["bash","scripts/stop.sh"],env=env,stdout=log,stderr=log,check=True)
        print("SCORED",name,result["success"],flush=True)
    print("COMPLETE",len(audit["trials"]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("study", help="unique study directory under HOUSE_DATA/benchmarks")
    p.add_argument("--repeats",type=int,default=20)
    args=p.parse_args()
    if Path(args.study).name!=args.study or not 1<=args.repeats<=20:p.error("invalid study or count")
    os.chdir(ROOT)
    out=DATA/"benchmarks"/args.study
    out.mkdir(parents=True,exist_ok=True)
    with (DATA/"benchmarks/controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run_study(out,args.repeats)
