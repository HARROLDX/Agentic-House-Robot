"""Scan-built map, pose-graph corrections and EGO local trajectories."""
import ctypes
import heapq
import math
import numpy as np
from scipy.ndimage import distance_transform_edt,label as connected_components
from scipy.spatial.transform import Rotation

RES=.10
SIDE=340
LIDAR=np.array([-.28,0.,1.62])
ROOMS={"kitchen":[5.0,-.4],"bedroom":[-6.0,.1],"living":[1.4,.4]}
def transform(xyz,R=None):
    T=np.eye(4)
    T[:3,3]=xyz
    if R is not None: T[:3,:3]=R
    return T
def mat(row):
    return transform(row[:3],Rotation.from_quat(row[3:7]).as_matrix())
def act(T,p):
    return np.asarray(p)@T[:3,:3].T+T[:3,3]
def angle(a): return math.atan2(math.sin(a),math.cos(a))
def cell(p): return np.clip(np.rint(np.asarray(p)/RES).astype(int)+SIDE//2,0,SIDE-1)
def metric(i): return (np.asarray(i)-SIDE//2)*RES
class Mapping:
    def __init__(self,prior):
        self.initial=transform([prior[0],prior[1],0],Rotation.from_euler("z",prior[2]).as_matrix())@transform(LIDAR)
        self.corrections={}
        self.samples={}
        self.raw={}
        self.logodds=np.zeros((SIDE,SIDE),np.float32)
        self.last=0.
        self.last_anchor=None
    def correction(self,t):
        if not self.corrections: return self.initial
        times=sorted(self.corrections)
        idx=max(0,np.searchsorted(times,t,side="right")-1)
        return self.initial@self.corrections[times[idx]]
    def base(self,t=None):
        t=self.last if t is None else t
        return self.correction(t)@self.raw[t]@transform(-LIDAR)
    def update(self,packet):
        if "pose" not in packet: return
        t=round(float(packet["stamp"]),6)
        if self.last==t: return
        self.last=t
        self.raw[t]=mat(packet["pose"])
        rebuild=False
        for row in packet["graph"]:
            k=round(row[0],6)
            if k not in self.raw: continue
            corr=mat(row[1:])@np.linalg.inv(self.raw[k])
            old=self.corrections.get(k)
            if old is not None and np.linalg.norm(old-corr)>.025: rebuild=True
            self.corrections[k]=corr
        if rebuild:
            self.logodds.fill(0)
            for stamp,points in self.samples.items(): self.insert(stamp,points)
        pos=self.raw[t]
        if self.last_anchor is None or np.linalg.norm(self.last_anchor[:3,3]-pos[:3,3])>.12 or np.linalg.norm(self.last_anchor[:3,:3]-pos[:3,:3])>.22:
            self.last_anchor=pos
            points=packet["body"]
            self.samples[t]=points
            self.insert(t,points)
    def insert(self,t,points):
        T=self.correction(t)@self.raw[t]
        world=act(T,points)
        p=world[(world[:,2]>.07)&(world[:,2]<1.60)]
        if len(p)==0: return
        idx=cell(p[:,:2])
        idx=np.unique(idx,axis=0)
        start=cell(T[:2,3])
        # Clear observed beam interiors and accumulate occupied endpoints.
        frac=np.arange(0,1,.025)
        ends=idx-start
        clear=np.rint(start[None,None,:]+ends[:,None,:]*frac[None,:,None]).astype(int)
        free=np.unique(clear.reshape(-1,2),axis=0)
        self.logodds[tuple(free.T)]-=.48
        self.logodds[tuple(idx.T)]+=1.5
        np.clip(self.logodds,-4,6,out=self.logodds)
    def route(self,target,standoff=.20):
        base=self.base()
        start=tuple(cell(base[:2,3]))
        target=np.asarray(target,dtype=float)
        seen=self.logodds
        blocked=seen>.85
        clearance=distance_transform_edt(~blocked)*RES
        safe=clearance>.33
        if not safe[start]:
            # A cell touched by noisy sensor endpoints may be the current footprint.
            if clearance[start]<.16: raise RuntimeError("insufficient sensed clearance")
            safe[start]=True
        dest=tuple(cell(target))
        components,_=connected_components(safe)
        reachable=(components==components[start]) & safe
        candidates=np.argwhere(reachable)
        if not len(candidates) or np.min(np.linalg.norm(candidates-np.asarray(dest),axis=1))*RES>standoff+1e-8:
            raise RuntimeError("goal outside reachable footprint")
        # Pick the closest reachable point with target-distance tolerance.
        queue=[(0.,0.,start)]
        cost={start:0.}
        parent={}
        while queue:
            _,g,p=heapq.heappop(queue)
            if g!=cost[p]: continue
            if np.hypot(p[0]-dest[0],p[1]-dest[1])*RES<=standoff:
                route=[p]
                while p!=start:
                    p=parent[p];route.append(p)
                pts=metric(route[::-1])
                return pts
            for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,-1),(1,-1),(-1,1)):
                x,y=p[0]+dx,p[1]+dy
                if not (1<=x<SIDE-1 and 1<=y<SIDE-1 and safe[x,y]):continue
                if dx and dy and not (safe[x,p[1]] and safe[p[0],y]):continue
                d=1.4142 if dx and dy else 1.
                step=d*(1.+(1.0 if seen[x,y]==0 else 0)+.14/max(.10,clearance[x,y]-.26))
                ng=g+step
                if ng<cost.get((x,y),math.inf):
                    cost[x,y]=ng;parent[x,y]=p
                    heapq.heappush(queue,(ng+math.hypot(x-dest[0],y-dest[1]),ng,(x,y)))
        raise RuntimeError("no route on the observed map")
def room_approach(mapping, target, center):
    """Choose a reachable pose while respecting the room-center arrival tolerance."""
    if not center:
        route = mapping.route(target, .85)
        return route, route[-1], .23
    try:
        return mapping.route(target, .08), target, .20
    except RuntimeError as error:
        if str(error) != "goal outside reachable footprint":
            raise
    route = mapping.route(target, .20)
    offset = np.linalg.norm(route[-1] - target)
    tolerance = .20 - offset
    if tolerance < .015:
        raise RuntimeError("no reachable room-center approach within arrival tolerance")
    return route, route[-1], min(.10, tolerance)


class Ego:
    def __init__(self,library):
        self.lib=ctypes.CDLL(str(library))
        fp=np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        self.f=self.lib.household_plan
        self.f.argtypes=[fp,ctypes.c_int,ctypes.c_double,fp,ctypes.c_int,fp,ctypes.c_int]
        self.f.restype=ctypes.c_int
    def plan(self,mapping,route):
        b=mapping.base()
        xy=b[:2,3]
        yaw=np.arctan2(b[1,0],b[0,0])
        route=np.array(route[:18])
        route[0]=xy
        if len(route)<3: return np.empty((0,2))
        s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(route,axis=0),axis=1))]
        steps=np.linspace(0,s[-1],max(7,round(s[-1]/.22)+1))
        pts=np.column_stack([np.interp(steps,s,route[:,k]) for k in range(2)])
        obs=metric(np.argwhere(mapping.logodds>.85))
        obs=np.ascontiguousarray(obs[np.linalg.norm(obs-xy,axis=1)<6.])
        result=np.empty((2048,2),np.float64)
        n=self.f(pts,len(pts),yaw,obs,len(obs),result,len(result))
        return result[:n]


def frontier_goal(mapping, attempted):
    """Choose a reachable observed cell beside unexplored space."""
    from scipy.ndimage import binary_dilation
    grid = mapping.logodds
    free = (grid < 0) & (distance_transform_edt(grid <= .85) * RES > .38)
    start = tuple(cell(mapping.base()[:2, 3]))
    free[start] = True
    regions, _ = connected_components(free)
    edge = free & (regions == regions[start]) & binary_dilation(grid == 0)
    candidates = metric(np.argwhere(edge))
    position = mapping.base()[:2, 3]
    for prior in [position, *attempted]:
        candidates = candidates[np.linalg.norm(candidates - prior, axis=1) > .5]
    if not len(candidates):
        raise RuntimeError("no unvisited reachable frontier; turn to observe more space")
    return candidates[np.argmin(np.linalg.norm(candidates - position, axis=1))]
