"""Agent-callable household skills. No access to simulator object transforms."""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image
from household.room_priors import read_room_priors
from household.skill_programs import valid_value
from household.arm import Arm
from household.decisions import decide_support
from household.placement import desk_release_poses, find_room_desk
from household.spatial import relation
from household.relocation import resolve_retrieval
from household.navigation import Mapping,Ego,ROOMS,act,angle,room_approach,transform
from household.wire import connect,send,receive,serve

class Robot:
    def __init__(self,data,ep,prior):
        self.data,self.ep=data,ep
        self.plant=connect(ep/"plant.sock")
        self.slam=connect(ep/"slam.sock")
        self.map=Mapping(prior)
        self.ego=Ego(data/"build/ego/libhousehold_ego.so")
        self.arm=Arm(data/"assets/fetch.urdf")
        self.unfamiliar = (ep / "unfamiliar").exists()
        priors = ep / "room-priors.json"
        self.room_priors = read_room_priors(priors) if priors.exists() else {}
        self.room_views = {}
        self.visited_frontiers = []
        self.memory={}
        self.transfers=[]
        self.held=None
        self.held_bottle_points=np.empty((0,3))
        self.watch=["bottle","desk","bin","drawer handle","carton"]
        self.watch_idx=0
        self.seq=0
        self.rgb_seq=0
        self.frame={}
        self.last_lio=0
        for _ in range(32):
            self.step()
            if self.map.last:break
        if not self.map.last: raise RuntimeError("FAST-LIO initialization failed")
        if (ep/"state.npz").exists():
            with np.load(ep/"state.npz",allow_pickle=False) as state:
                self.map.logodds[:]=state["grid"]
                self.map.raw.update(dict(zip(state["times"],state["poses"])))
                self.map.corrections.update(dict(zip(state["ctimes"],state["corrections"])))
                self.map.samples.update({float(k[5:]):state[k] for k in state.files if k.startswith("scan_")})
                self.memory=json.loads(str(state["memory"]))
                if "room_views" in state: self.room_views = json.loads(str(state["room_views"]))
                if "frontiers" in state: self.visited_frontiers = json.loads(str(state["frontiers"]))
                self.held=json.loads(str(state["held"]))
                if "transfers" in state:self.transfers=json.loads(str(state["transfers"]))
                if "held_bottle_points" in state:self.held_bottle_points=state["held_bottle_points"]
                if "watch" in state:self.watch=json.loads(str(state["watch"]))
                self.rgb_seq=max(self.rgb_seq,int(state["frame_idx"]))
        self.step(rgb=True)

    def save(self):
        m=self.map
        with (self.ep/"state.tmp").open("wb") as f:
            np.savez_compressed(f,grid=m.logodds,times=list(m.raw),poses=list(m.raw.values()),
                ctimes=list(m.corrections),corrections=list(m.corrections.values()),
                room_views=json.dumps(self.room_views),frontiers=json.dumps(self.visited_frontiers),
                memory=json.dumps(self.memory),held=json.dumps(self.held),held_bottle_points=self.held_bottle_points,
                watch=json.dumps(self.watch),frame_idx=self.rgb_seq,transfers=json.dumps(self.transfers),
                **{"scan_"+str(t):scan for t,scan in m.samples.items()})
        (self.ep/"state.tmp").replace(self.ep/"state.npz")

    def step(self,v=0.,w=0.,rgb=False,targets=None,tilt_deg=None):
        rgb=rgb or (self.seq%15==0)
        req=dict(v=v,w=w,rgb=rgb)
        if tilt_deg is not None:req["tilt_deg"]=tilt_deg
        if targets: req.update(names=list(targets),positions=list(targets.values()))
        send(self.plant,**req)
        x=receive(self.plant)
        send(self.slam,imu=x["imu"],start=x["start"],scan=x["scan"])
        y=receive(self.slam)
        self.map.update(y)
        self.frame=x
        if self.held and (abs(v)>.01 or abs(w)>.02):
            self.check_grip()
        self.seq+=1
        if self.map.last and self.map.last< float(x["start"])-.5: raise RuntimeError(f"FAST-LIO stale at {self.map.last:.2f}s (scan {float(x['start']):.2f}s, {len(x['scan'])} points)")
        if rgb and "rgb" in x:
            self.rgb_seq+=1
            Image.fromarray(x["rgb"]).save(self.ep/f"view-{self.rgb_seq:04d}.jpg",quality=90)
            if (abs(v)>.02 or abs(w)>.05) and self.watch:
                label=self.watch[self.watch_idx % len(self.watch)]
                self.watch_idx+=1
                if label!=self.held:self.observe(x,label,passive=True)
        return x

    @property
    def rooms(self):
        if not self.unfamiliar:
            return ROOMS
        observed = {name: self.map.base(view["stamp"])[:2, 3].tolist()
                    for name, view in self.room_views.items()}
        return {**self.room_priors, **observed}

    def status(self):
        M=self.map.base()
        return dict(xy=M[:2,3].round(3).tolist(),yaw=float(np.arctan2(M[1,0],M[0,0])),
                    held=self.held,watch=self.watch,mapped_scans=len(self.map.samples),pgo_keyframes=len(self.map.corrections),
                    rooms=self.rooms, unfamiliar=self.unfamiliar,
                    spatial_memory={"held": self.held, "rooms": self.rooms, "observations": {k: {"stamp": v["stamp"], "xyz": self.location(k).round(3).tolist(),
                        "source": v.get("source", "RGB-D")} for k, v in self.memory.items()},
                        "transfers": [{"subject": t["subject"], "pick_stamp": t["pick_stamp"],
                            "origin_xyz": act(self.map.base(t["origin"]["stamp"]), t["origin"]["base"]).round(3).tolist(),
                            "surface": t.get("surface"), "release_stamp": t.get("release", {}).get("stamp"),
                            "release_xyz": (act(self.map.base(t["release"]["stamp"]), t["release"]["base"]).round(3).tolist()
                                            if "release" in t else None)}
                            for t in self.transfers]}, objects={k:self.location(k).round(3).tolist() for k in self.memory},
                    latest_view=f"view-{self.rgb_seq:04d}.jpg")

    def location(self,label):
        if self.held is not None and label==self.held:
            return act(self.map.base(),self.arm.fk(self.armq())[:3,3])
        m=self.memory[label]
        return act(self.map.base(m["stamp"]),np.array(m["base"]))

    def inspect(self,label,grasp=False,expected=None):
        for _ in range(3): self.step(rgb=True)
        return self.observe(self.frame,label,grasp,expected=expected)

    def observe(self,x,label,grasp=False,passive=False,expected=None):
        if "rgb" not in x: raise RuntimeError("camera has no rendered RGB-D")
        constrain={}
        if expected is not None:
            cam_map=self.map.base()@transform(x["cam_xyz"],x["cam_R"])
            constrain={"expected":act(np.linalg.inv(cam_map),expected),"gate":.65 if label in ("desk","table","bin") else .28}
        try:
            with connect(self.ep/"vision.sock") as sock:
                send(sock,rgb=x["rgb"],depth=x["depth"],K=x["K"],label=label,grasp=grasp,**constrain)
                o=receive(sock)
        except (OSError, EOFError) as error:
            raise RuntimeError(f"vision service unavailable for {label}: {error}") from error
        if "error" in o: raise RuntimeError(str(o["error"]))
        if not len(o["scores"]):return {"seen":False,"label":label}
        cam=transform(x["cam_xyz"],x["cam_R"])
        points=act(cam,o["target_points"])
        # Exclude points on the carried object and hand from support observations.
        if self.held:
            hand=self.arm.fk(self.armq())[:3,3]
            points=points[np.linalg.norm(points-hand,axis=1)>.23]
        if len(points)<16 or (passive and float(o["scores"][0])<.48):
            return {"seen":False,"label":label}
        center=np.median(points,axis=0)
        basket=label=="bin" or "wastebasket" in label or "trash can" in label
        if basket:
            height=np.quantile(points[:,2],.94)
            span=np.ptp(points[:,:2],axis=0)
            if height<.18 or height>.80 or max(span)<.16 or max(span)>1.05:
                return {"seen":False,"label":label}
        if label in ("table","desk","countertop") or basket:
            if label in ("table","desk","countertop"):
                if np.linalg.norm(np.ptp(points[:,:2],axis=0))<.36:
                    return {"seen":False,"label":label}
                # Prefer a broad horizontal patch over the tops of items on the desk.
                z=points[:,2]
                hist,edges=np.histogram(z,bins=np.arange(-.2,2.06,.025))
                levels=(edges[1:]+edges[:-1])/2
                min_height=.25 if label=="table" else .48
                scores=np.where((levels>min_height)&(levels<1.30),hist,0)
                if np.max(scores)<14:return {"seen":False,"label":label}
                top=levels[np.argmax(scores)]
            else:top=np.quantile(points[:,2],.90)
            surface=points[abs(points[:,2]-top)<.04]
            if len(surface)>10:
                center=np.median(surface,axis=0)
                if basket:center[:2]=(np.quantile(surface[:,:2],.03,axis=0)+np.quantile(surface[:,:2],.97,axis=0))/2
        self.record_observation(label, center, points, score=float(o["scores"][0]), passive=passive)
        mask=o["mask"]
        overlay=x["rgb"].copy()
        overlay[mask]=(overlay[mask]*.55+np.array([30,220,60])*.45).astype("uint8")
        Image.fromarray(overlay).save(self.ep/f"mask-{self.rgb_seq:04d}.jpg")
        if grasp:return o,cam
        return {"seen":True,"label":label,"xyz":self.location(label).tolist(),"confidence":float(o["scores"][0])}

    def record_observation(self, label, center, points, *, source="RGB-D", score=None, passive=False):
        record = dict(stamp=self.map.last, base=center.tolist(), source=source)
        if score is not None:
            record["score"] = score
        world=act(self.map.base(),center)
        rooms = self.rooms
        room = min(rooms, key=lambda name: np.linalg.norm(world[:2]-rooms[name])) if rooms else None
        record["room_hint"]=room
        record["points"]=points[::max(1,int(np.ceil(len(points)/384)))].round(4).tolist()
        with (self.ep/"observations.jsonl").open("a") as log:
            log.write(json.dumps({"label":label,"frame":self.rgb_seq,"passive":passive,**record})+"\n")
        self.memory[label]=record
        if room:
            self.memory[room+"/"+label]=record
        (self.ep/"memory.json").write_text(json.dumps(self.memory,indent=2))

    def face(self,heading):
        for _ in range(70):
            yaw=self.status()["yaw"]
            err=angle(heading-yaw)
            if abs(err)<.065:break
            self.step(w=np.clip(err*2,-.9,.9))
        self.step()
        return abs(angle(heading-self.status()["yaw"]))<.12

    def navigate(self,xy,tol=.24,max_steps=500):
        xy=np.asarray(xy,float)
        path=[]
        origin=self.map.base()[:2,3].copy()
        at=origin
        no_progress=0
        for k in range(max_steps):
            M=self.map.base()
            pos=M[:2,3]
            yaw=np.arctan2(M[1,0],M[0,0])
            if np.linalg.norm(xy-pos)<tol:
                self.step();return {"arrived":True,"steps":k,"xy":pos.tolist()}
            if k%10==0 or len(path)<2:
                route=self.map.route(xy,.08)
                if len(route)<3:
                    route=np.linspace(pos,xy,5)
                bearing=np.arctan2(*(route[min(6,len(route)-1)]-pos)[::-1])
                # Rotate on the spot before asking for a forward car trajectory.
                if abs(angle(bearing-yaw))>.60:
                    self.step(w=np.clip(2*angle(bearing-yaw),-.95,.95))
                    path=[]
                    continue
                for horizon in (18,12,8):
                    path=self.ego.plan(self.map,route[:horizon])
                    if len(path)>=2:break
                if len(path)<2:
                    self.step();raise RuntimeError("EGO optimizer rejected the local route")
            nearest=np.argmin(np.linalg.norm(path-pos,axis=1))
            ahead=path[nearest:]
            options=np.where(np.linalg.norm(ahead-pos,axis=1)>.32)[0]
            tgt=ahead[options[0]] if len(options) else ahead[-1]
            desired=np.arctan2(*(tgt-pos)[::-1])
            err=angle(desired-yaw)
            v=min(.38,max(.09,np.linalg.norm(xy-pos)*.6))*max(0.,np.cos(err))
            self.step(v if abs(err)<.75 else 0.,float(np.clip(2.4*err,-.95,.95)))
            if k%35==34:
                no_progress=no_progress+1 if np.linalg.norm(pos-at)<.10 else 0
                at=pos.copy()
                if no_progress>=2:break
        self.step()
        raise RuntimeError("navigation stopped before arrival")

    def dock(self,label):
        if self.held!="bottle" or label.split("/")[-1] not in ("desk","table"):
            return self._dock(label)
        # Keep the selected destination observation fixed while passing other furniture.
        watching=self.watch
        self.watch=[]
        try:
            return self._dock(label)
        finally:
            self.watch=watching

    def _dock(self,label):
        remembered=self.location(label).copy()
        target=remembered[:2]
        query=label.split("/",1)[-1]
        pos=self.map.base()[:2,3]
        theta=np.arctan2(*(pos-target)[::-1])
        candidates=[]
        ground=self.memory[label]["base"][2]<.30
        basket="wastebasket" in query or query=="bin"
        radii=(.47,.49,.53) if ground else ((.55,.59,.63) if basket else (.67,.77,.84))
        ideal=radii[0]
        for radius in radii:
            for offset in (0,.40,-.40,.8,-.8,1.25,-1.25,1.75,-1.75,math.pi):
                a=theta+offset
                p=target+radius*np.array([np.cos(a),np.sin(a)])
                try:route=self.map.route(p,.095)
                except RuntimeError:continue
                travel=np.linalg.norm(np.diff(route,axis=0),axis=1).sum()
                candidates.append((travel+.3*abs(offset)+1.8*abs(radius-ideal),p))
        for _,p in sorted(candidates,key=lambda item:item[0])[:7]:
            try:self.navigate(p,tol=.06 if ground else .105)
            except RuntimeError as exc:
                if not any(word in str(exc) for word in ("optimizer","footprint","clearance","navigation stopped")):raise
                continue
            self.face(np.arctan2(*(target-self.map.base()[:2,3])[::-1]))
            base_target=act(np.linalg.inv(self.map.base()),self.location(label))
            d=base_target-np.asarray(self.step(rgb=True)["cam_xyz"])
            pitch=float(np.rad2deg(np.arctan2(-d[2],np.hypot(d[0],d[1]))))
            self.step(rgb=True,tilt_deg=pitch)
            result=self.inspect(query,expected=remembered)
            if not result["seen"]:
                # The camera can finish a tilt with the gripper in the crop.
                self.face(self.status()["yaw"]+.15)
                result=self.inspect(query,expected=remembered)
            if result["seen"]:return result
        raise RuntimeError("no accessible grasp approach")

    def move_joints(self,goals,ticks=32):
        observed=dict(zip(self.frame["joint_names"],self.frame["joints"]))
        for i in range(1,ticks+1):
            u=min(1.,i/max(1,ticks-8))
            vals={k: float((1-u)*observed[k]+u*v) for k,v in goals.items()}
            self.step(targets=vals)
        now=dict(zip(self.frame["joint_names"],self.frame["joints"]))
        return {k:float(now[k]) for k in goals}

    def armq(self):
        q=dict(zip(self.frame["joint_names"],self.frame["joints"]))
        return np.array([q[n] for n in self.arm.names])

    def arm_to(self,pose):
        q=self.arm.solve(pose,self.armq())
        if q is None: raise RuntimeError("unreachable wrist pose")
        self.move_joints(dict(zip(self.arm.names,q)),ticks=25)
        real=self.arm.fk(self.armq())
        # The URDF limits torso speed to 0.1 m/s; keep the command while it settles.
        for _ in range(40):
            if np.linalg.norm(real[:3,3]-pose[:3,3])<.035:break
            self.step()
            real=self.arm.fk(self.armq())
        if np.linalg.norm(real[:3,3]-pose[:3,3])>.055: raise RuntimeError(f"wrist tracking error: requested {pose[:3,3].round(3)}, measured {real[:3,3].round(3)}, joint error {(self.armq()-q).round(3)}")

    def fingers(self,opening):
        names=["l_gripper_finger_joint","r_gripper_finger_joint"]
        values=self.move_joints(dict.fromkeys(names,opening/2),ticks=14)
        return sum(values.values())

    def stow(self):
        if self.held:raise RuntimeError("cannot stow an occupied gripper")
        self.fingers(.10)
        self.move_joints(dict(zip(self.arm.names,[.20,1.29,.90,0,-1.65,0,.85,0])),ticks=35)
        return {"stowed":True}

    def tuck_empty(self):
        if self.held:raise RuntimeError("compact travel posture requires an empty hand")
        # The normal working posture projects 0.88 m sideways. This pose
        # keeps the arm above the wheelbase through doors and beside open drawers.
        tucked=[.20,1.4,1.2,2.06,-2.2,0.,-1.4,0.]
        self.move_joints(dict(zip(self.arm.names,tucked)),ticks=40)
        if np.linalg.norm(self.arm.fk(self.armq())[:2,3])>.38:
            raise RuntimeError("arm did not retract for travel")

    def bottle_grasp(self,cloud,cam,proposals):
        """Use the visible cap to center the jaws on the straight flanks of an upright bottle."""
        if not len(proposals):
            return None
        points=act(cam,cloud)
        low,top=np.quantile(points[:,2],[.02,.98])
        if low < -.03 or not .105<top-low<.30:
            return None
        neck=points[points[:,2]>top-.028]
        if len(neck)<12:
            return None
        xy=np.mean(np.quantile(neck[:,:2],[.04,.96],axis=0),axis=0)
        radial=xy/np.linalg.norm(xy)
        body=points[(points[:,2]>low+.038)&(points[:,2]<top-.048)]
        if len(body)<12:
            return None
        # A tapered neck can slip vertically between parallel pads. Place the
        # pads on the straight flanks instead; the visible cap centers the gap
        # even when the RGB-D camera sees only the near side of the body.
        center_z=low+.52*(top-low)
        bearings=np.arctan2(radial[1],radial[0])+np.deg2rad([0.,25.,-25.,50.,-50.,67.,-67.])
        candidates=[]
        for bearing in bearings:
            approach=np.array([np.cos(bearing),np.sin(bearing),0.])
            jaw=np.array([-approach[1],approach[0],0.])
            extent=2*np.quantile(np.abs((body[:,:2]-xy)@jaw[:2]),.96)
            if extent>.095:continue
            # At floor height an oblique approach can keep the forearm above
            # the ground while the horizontal jaws close about the same axis.
            for pitch in ((0., .55, .90) if low < .35 else (0.,)):
                axis = np.cos(pitch) * approach + [0., 0., -np.sin(pitch)]
                goal = transform([*xy, center_z], np.column_stack([axis, jaw, np.cross(axis, jaw)]))
                hover = goal.copy()
                hover[:3, 3] -= .126 * axis
                staging = hover.copy()
                staging[:2, 3] -= .08 * radial
                staging[2, 3] = top + .11
                cost = extent + .020 * (1 - approach[:2] @ radial) + .005 * pitch
                candidates.append((cost, staging, hover, goal))
        waypoints=None
        for _,staging,hover,goal in sorted(candidates,key=lambda v:v[0]):
            q=self.armq()
            for pose in (staging,hover,goal):
                q=self.arm.solve(pose,q)
                if q is None:break
            if q is not None:
                waypoints=(staging,hover,goal)
                break
        if waypoints is None:
            return None
        staging,hover,goal=waypoints
        print("bottle approach",np.round([p[:3,3] for p in waypoints],3).tolist(),flush=True)
        # Unfold before lowering to the clear approach corridor beside the bottle.
        self.fingers(.10)
        self.arm_to(staging)
        self.arm_to(hover)
        self.arm_to(goal)
        opening=self.fingers(0.)
        print("bottle closure",round(opening,4),self.arm.fk(self.armq())[:3,3].round(3).tolist(),flush=True)
        if opening<.006:
            raise RuntimeError("empty gripper after bottle approach")
        return goal,opening

    def engage(self,label):
        if self.held:raise RuntimeError("gripper already occupied")
        expected=self.location(label) if label in self.memory else None
        result=self.inspect(label,True,expected=expected)
        if isinstance(result,dict):return result
        o,cam=result
        pick=None
        poses=[]
        if "handle" in label:
            pts=act(cam,o["target_points"])
            center=np.median(pts,axis=0)
            _,_,vh=np.linalg.svd(pts-center,full_matrices=False)
            bar=vh[0]
            approach=np.cross(bar,[0.,0.,1.])
            if np.linalg.norm(approach)>.7:
                approach/=np.linalg.norm(approach)
                if approach@center<0:approach=-approach
                close=np.array([0.,0.,1.])
                poses.append(transform(center+.004*approach,np.column_stack([approach,close,np.cross(approach,close)])))
        rows=o.get("grasps",[])
        if label=="bottle":
            seated=self.bottle_grasp(o["target_points"],cam,rows)
            if seated is not None:return seated
        boxlike=label in ("box","carton","cardboard box")
        if boxlike:
            target_points=act(cam,o["target_points"])
            lo,hi=np.quantile(target_points,[.02,.98],axis=0)
            middle=(lo+hi)/2
            top=target_points[target_points[:,2]>=np.quantile(target_points[:,2],.62)]
            if len(top)>25 and len(rows):
                # For cartons, broad top faces constrain both the insertion
                # direction and jaw axis more tightly than a single seed point.
                top_xy=np.median(top[:,:2],axis=0)
                _,_,axes=np.linalg.svd(top[:,:2]-top_xy,full_matrices=False)
                lateral=np.r_[axes[-1],0.]
                approach=np.array([0.,0.,-1.])
                xy=(np.quantile(top[:,:2],.02,axis=0)+np.quantile(top[:,:2],.98,axis=0))/2
                z=max(.044,hi[2]-.020)
                poses.append(transform([*xy,z],np.column_stack([approach,lateral,np.cross(approach,lateral)])))
            def vertical_score(row):
                R=cam[:3,:3]@row[4:13].reshape(3,3)
                width=np.ptp(target_points@R[:,1])
                return row[0]-.8*R[2,0]-5*max(0.,width-.068)
            rows=sorted(rows,key=vertical_score,reverse=True)
        for row in rows:
            pose=cam@transform(row[13:16],row[4:13].reshape(3,3))
            pose[:3,3]+=.5*row[3]*pose[:3,0]
            if boxlike:
                # Center the jaw gap on the segmented carton while retaining the
                # orientation and insertion direction proposed by GraspNet.
                pose[:3,3]+=np.clip(middle-pose[:3,3],-.045,.045)
            poses.append(pose)
        for pose in poses:
            for flip in (False,True):
                T=pose.copy()
                if flip:T[:3,1:3]*=-1
                pre=T.copy();pre[:3,3]-=.095*T[:3,0]
                if self.arm.solve(pre,self.armq()) is not None and self.arm.solve(T,self.armq()) is not None:
                    pick=(pre,T);break
            if pick:break
        if not pick:raise RuntimeError("no reachable GraspNet candidate")
        pre,T=pick
        print("grasp poses",pre[:3,3],T[:3,3],T[:3,0],flush=True)
        self.fingers(.10)
        if boxlike:
            above=pre.copy();above[2,3]+=.16
            if self.arm.solve(above,self.armq()) is not None:self.arm_to(above)
        self.arm_to(pre)
        self.arm_to(T)
        opening=self.fingers(0.)
        if opening<.005:raise RuntimeError("empty gripper after closure")
        return T,opening

    def pick(self,label):
        grasp=self.engage(label)
        if isinstance(grasp,dict):return grasp
        T,opening=grasp
        if label=="bottle" and "points" in self.memory[label]:
            self.held_bottle_points=act(np.linalg.inv(self.arm.fk(self.armq())),self.memory[label]["points"])
        lift=T.copy();lift[2,3]+=.14
        self.arm_to(lift)
        actual=dict(zip(self.frame["joint_names"],self.frame["joints"]))
        if actual["r_gripper_finger_joint"]+actual["l_gripper_finger_joint"]<.005:raise RuntimeError("grasp lost on lift")
        self.held=label
        origin=self.memory[label]
        self.transfers.append({"subject":label,"origin":{"base":origin["base"],"stamp":origin["stamp"]},
                               "pick_stamp":self.map.last})
        for key in list(self.memory):
            if key.endswith("/"+label):del self.memory[key]
        return {"lifted":label,"jaw_opening":opening}

    def carry(self):
        if not self.held:raise RuntimeError("no carried object")
        T=self.arm.fk(self.armq())
        if self.held in ("box","cardboard box","carton"):
            # A downward grasp puts the elbow over the forward camera if carried
            # high across the chest. Keep these small payloads low to the side.
            points=([.28,.45,.62],[.36,.38,.68],[.40,.29,.67])
        elif self.held=="bottle" and T[2,0]<-.92:
            points=([.57,-.12,1.04],[.58,0.,1.04])
        else:
            points=([.44,-.16,1.00],[.54,-.14,1.0],[.57,0.,1.02])
        for point in points:
            goal=T.copy();goal[:3,3]=point
            if self.arm.solve(goal,self.armq()) is not None:
                self.arm_to(goal)
                q=dict(zip(self.frame["joint_names"],self.frame["joints"]))
                if q["r_gripper_finger_joint"]+q["l_gripper_finger_joint"]<.005:
                    self.held=None
                    raise RuntimeError("grasp lost while retracting")
                return {"carrying":self.held,"wrist_xyz":self.arm.fk(self.armq())[:3,3].tolist()}
        raise RuntimeError("no reachable transport posture")

    def check_grip(self):
        q=dict(zip(self.frame["joint_names"],self.frame["joints"]))
        if self.held and q["r_gripper_finger_joint"]+q["l_gripper_finger_joint"]<.004:
            lost=self.held
            self.held=None
            self.memory.pop(lost,None)
            raise RuntimeError(f"lost {lost}; re-observe before continuing")

    def place(self,label):
        if not self.held:raise RuntimeError("no carried object")
        self.check_grip()
        expected=self.location(label) if label in self.memory else None
        result=self.inspect(label,expected=expected)
        if not result["seen"]:return result
        pos=np.asarray(self.memory[label]["base"])
        T=self.arm.fk(self.armq())
        T[:3,3]=pos+[0.,0.,.17]
        if "wastebasket" in label or label=="bin":
            # A small carton can be released just inside the near half of the rim.
            direction=pos[:2]/max(.01,np.linalg.norm(pos[:2]))
            for inset in (0.,.045,.08):
                T[:2,3]=pos[:2]-inset*direction
                if self.arm.solve(T,self.armq()) is not None:break
        if self.held=="bottle" and label in ("desk","table"):
            record=self.memory[label]
            low,high=(.57,.93) if label=="desk" else (.25,1.30)
            if not low<=record["base"][2]<=high:
                raise RuntimeError("new observation is inconsistent with the target surface height")
            above,T=desk_release_poses(self.arm,self.armq(),record,getattr(self,"held_bottle_points",None))
            self.arm_to(above)
        else:
            self.arm_to(T)
            T[2,3]-=.055
        self.arm_to(T)
        self.check_grip()
        wrist=self.arm.fk(self.armq())
        wrist_stamp=self.map.last
        released_center=wrist[:3,3]
        if self.held=="bottle" and len(self.held_bottle_points):
            released_center=act(wrist,np.median(self.held_bottle_points,axis=0))
        self.fingers(.10)
        released=self.held;self.held=None
        transfer=next((t for t in reversed(self.transfers) if t["subject"]==released),None)
        if transfer is not None and "release" not in transfer:
            anchor=act(np.linalg.inv(self.map.base()) @ self.map.base(wrist_stamp),released_center)
            transfer.update(release={"stamp":self.map.last,"base":anchor.tolist()},
                            surface=label,target=self.memory[label])
        self.held_bottle_points=np.empty((0,3))
        record=dict(stamp=self.map.last,base=T[:3,3].tolist(),source="release estimate")
        self.memory[released]=record
        for key in list(self.memory):
            if key.endswith("/"+released):del self.memory[key]
        T[2,3]+=.15
        self.arm_to(T)
        return {"released":released,"target":label,"verified_on_support":False}

    def drawer(self,opening,label):
        grasp=self.engage(label)
        if isinstance(grasp,dict):return grasp
        T,_=grasp
        before=self.location(label)
        direction=before[:2]-self.map.base()[:2,3]
        direction/=max(.001,np.linalg.norm(direction))
        # Keep the wrist seated on the bar while the base rolls along the slide.
        yaw=self.status()["yaw"]
        forward=np.array([math.cos(yaw),math.sin(yaw)])
        if forward@direction <.88:
            self.fingers(.1)
            raise RuntimeError("approach drawer face-on before operating it")
        if opening:
            self.memory["closed/"+label]=dict(self.memory[label])
        sign=-1. if opening else 1.
        start=self.map.base()[:2,3].copy()
        for _ in range(105):
            self.step(v=sign*(.11 if opening else .24))
            moved=sign*(self.map.base()[:2,3]-start)@forward
            if moved>.27:break
        self.step()
        self.fingers(.10)
        away=T.copy();away[:3,3]-=.08*T[:3,0]
        self.arm_to(away)
        evidence=self.inspect(label)
        if not evidence["seen"]:raise RuntimeError("handle not visible for verification")
        travel=float(sign*(self.location(label)[:2]-before[:2])@direction)
        if not opening and "closed/"+label in self.memory:
            remaining=float(np.linalg.norm(self.location(label)[:2]-self.location("closed/"+label)[:2]))
            if remaining>.09:raise RuntimeError(f"handle remains {remaining:.3f} m from observed closed pose")
        if travel<.12:raise RuntimeError(f"observed handle travel only {travel:.3f} m")
        return {"operation":"open" if opening else "close","observed_travel_m":travel}

    def dispatch(self,cmd):
        op=cmd["skill"]
        if isinstance(op, str) and op.startswith("motor_"):
            from household.motor_runtime import execute_motor, resolve_motor
            from household.skill_programs import validate_call
            validate_call(cmd)
            return execute_motor(self, resolve_motor(self, op))
        if op == "recall":
            # Queries can page backwards through the observation journal, including
            # sightings superseded in the current per-room index.
            from collections import deque
            before = cmd.get("before", math.inf)
            recent = deque(maxlen=8)
            journal = self.ep / "observations.jsonl"
            if journal.exists():
                with journal.open() as stream:
                    for line in stream:
                        row = json.loads(line)
                        if row["label"] == cmd["label"] and row["stamp"] < before:
                            xyz = act(self.map.base(row["stamp"]), row["base"])
                            recent.append({"stamp": row["stamp"], "room": row.get("room_hint"),
                                           "xyz": xyz.round(3).tolist(), "frame": row["frame"]})
            return {"sightings": list(recent), "held": self.held}
        if op == "remember_room":
            name = cmd["room"]
            if not self.unfamiliar or not valid_value("room", name):
                raise ValueError("room annotation requires discovery mode and a supported room name")
            self.room_views[name] = {"stamp": self.map.last, "frame": self.rgb_seq}
            return {"room": name, **self.room_views[name]}
        if op == "explore":
            from household.navigation import frontier_goal
            goal = frontier_goal(self.map, self.visited_frontiers)
            self.visited_frontiers.append(goal.tolist())
            return self.navigate(goal)
        if op == "search_near":
            support = cmd["reference"]
            if support not in self.memory:
                return {"seen": False, "reason": "inspect the proposed support first"}
            approach = self.dock(support)
            if approach.get("arrived") is False or approach.get("seen") is False:
                return approach
            # Dock leaves the camera aimed at the freshly measured support.
            # Search locally before considering a different remembered site.
            for yaw in (0., -.40, .80):
                if yaw:
                    self.face(self.status()["yaw"] + yaw)
                seen = self.inspect(cmd["label"])
                if seen["seen"]:
                    return seen
            return {"seen":False, "label":cmd["label"], "checked_support":support}
        if op=="retrace_waypoint":
            from household.retrace import retrace_waypoint
            return retrace_waypoint(self,cmd["stamp"])
        if op == "retrace_recent":
            from household.retrace import retrace_recent
            return retrace_recent(self)
        if op=="retrace_options":
            from household.retrace import retrace_options
            return retrace_options(self)
        if op=="fold_shirt":
            from household.shirt import fold_shirt
            return fold_shirt(self)
        if op=="resolve_retrieval":
            if self.unfamiliar and cmd["room"] not in self.rooms:
                return {"selected":"untracked", "reason":"room not yet identified"}
            return resolve_retrieval(self.map,self.memory,self.transfers,self.held,cmd["subject"],cmd["room"], self.rooms)
        if op=="decide_support":
            evidence=self.dispatch({"skill":"relation","predicate":"on","subject":cmd["subject"],"reference":cmd["reference"]})
            return {**decide_support(cmd["proposed"],evidence["state"]),"evidence":evidence}
        if op=="relation":
            subject,reference=cmd["subject"],cmd["reference"]
            if self.held and subject.split("/")[-1]==self.held:return {"state":"unknown","reason":"subject is held"}
            return relation(self.map,self.memory.get(subject),self.memory.get(reference),cmd["predicate"])
        if op=="watch":
            labels=cmd["labels"]
            if not isinstance(labels,list) or len(labels)>12 or not all(isinstance(v,str) and 0<len(v)<100 for v in labels):
                raise ValueError("watch requires up to 12 object descriptions")
            self.watch=list(dict.fromkeys(labels))
            return {"watch":self.watch}
        if op=="save_map":
            self.save();return self.status()
        if op=="status":return self.status()
        if op=="settle":
            for _ in range(14):self.step()
            if self.held:self.check_grip()
            return {"held":self.held,"settled_seconds":1.4}
        if op=="navigate_room":
            self.step(rgb=True,tilt_deg=24)
            center=cmd.get("center") is True
            target=self.rooms[cmd["room"]]
            route, goal, tolerance = room_approach(self.map, target, center)
            # A kitchen-to-bedroom path exceeds the fixed 50 s budget while
            # turning through the corridor. Bound the allowance by route length.
            route_m=np.linalg.norm(np.diff(route,axis=0),axis=1).sum()
            compact=not self.held and (center or route_m>8.5)
            if compact:self.tuck_empty()
            ticks=max(500,min(1200,120+math.ceil(route_m/.018)))
            for revision in range(4):
                try:
                    result = self.navigate(goal, tol=tolerance, max_steps=ticks)
                    break
                except RuntimeError as error:
                    if str(error) != "goal outside reachable footprint" or revision == 3:
                        raise
                    # The route to a distant room was chosen before the
                    # corridor was mapped. Rebind its endpoint to the updated map.
                    _, updated, tolerance = room_approach(self.map, target, center)
                    if np.linalg.norm(np.asarray(updated) - goal) < .04:
                        raise
                    goal = updated
            if compact:self.stow()
            return result
        if op=="navigate_xy":return self.navigate(cmd["xy"])
        if op=="inspect":return self.inspect(cmd["label"])
        if op=="search":
            label=cmd["label"];yaw=self.status()["yaw"]
            if self.held=="bottle" and label=="desk" and not self.unfamiliar:
                xy=self.map.base()[:2,3]
                room=min(ROOMS,key=lambda r:np.linalg.norm(xy-ROOMS[r]))
                return find_room_desk(self,room)
            if label in self.memory:
                remembered=self.location(label).copy()
                offset=remembered[:2]-self.map.base()[:2,3]
                if .32<np.linalg.norm(offset)<7.:
                    self.face(np.arctan2(offset[1],offset[0]))
                    obj=self.inspect(label,expected=remembered)
                    if obj["seen"]:return obj
            for i in range(8):
                self.face(yaw+i*np.pi/4)
                obj=self.inspect(label)
                if obj["seen"]:return obj
                if label=="bottle":
                    # At close range a floor bottle may lie below the desktop view.
                    self.step(rgb=True,tilt_deg=57)
                    obj=self.inspect(label)
                    if obj["seen"]:return obj
                    self.step(rgb=True,tilt_deg=26)
            return {"seen":False,"label":label}
        if op=="dock":return self.dock(cmd["label"])
        if op=="stow":return self.stow()
        if op=="carry":return self.carry()
        if op=="pick":return self.pick(cmd["label"])
        if op=="place":return self.place(cmd["label"])
        if op=="open_drawer" or op=="close_drawer":
            return self.drawer(op=="open_drawer",cmd.get("label","drawer handle"))
        if op=="look":
            self.face(self.status()["yaw"]+float(cmd.get("radians",0)))
            self.step(rgb=True,tilt_deg=cmd.get("tilt_deg"));return self.status()
        raise ValueError("unknown skill "+str(op))

if __name__=="__main__":
    data=Path(os.environ["HOUSE_DATA"]);ep=Path(os.environ["HOUSE_EP"])
    parser=argparse.ArgumentParser()
    parser.add_argument("--prior",nargs=3,type=float,default=[2.5,-.2,0.])
    args=parser.parse_args()
    robot=Robot(data,ep,args.prior)
    with serve(ep/"agent.sock") as listener:
        while True:
            con,_=listener.accept()
            with con:
                req=json.loads(str(receive(con)["command"]))
                started=float(robot.frame["start"])+.10
                try:result={"ok":True,"result":robot.dispatch(req)}
                except (RuntimeError,KeyError,ValueError) as e:result={"ok":False,"error":str(e)}
                robot.save()
                with (ep/"agent.jsonl").open("a") as f:f.write(json.dumps({"command":req,"sim_start":started,"sim_end":float(robot.frame["start"])+.10,**result})+"\n")
                try:send(con,result=json.dumps(result))
                except (BrokenPipeError,ConnectionResetError):pass
