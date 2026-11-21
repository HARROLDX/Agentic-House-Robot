"""Fetch arm kinematics from its actual URDF, in base_link coordinates."""
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from household.navigation import transform

class Arm:
    def __init__(self,urdf):
        joints=ET.parse(urdf).findall("joint")
        parents={j.find("child").get("link"):j for j in joints}
        chain=[]
        link="gripper_link"
        while link!="base_link":
            j=parents[link]
            chain.append(j)
            link=j.find("parent").get("link")
        self.chain=[]
        self.names=[]
        bounds=[]
        for j in reversed(chain):
            o=j.find("origin")
            xyz=np.fromstring(o.get("xyz","0 0 0"),sep=" ")
            rpy=np.fromstring(o.get("rpy","0 0 0"),sep=" ")
            kind=j.get("type")
            axis=np.fromstring(j.find("axis").get("xyz"),sep=" ") if kind!="fixed" else None
            self.chain.append((transform(xyz,Rotation.from_euler("xyz",rpy).as_matrix()),kind,axis))
            if kind!="fixed":
                self.names.append(j.get("name"))
                limit=j.find("limit")
                bounds.append((float(limit.get("lower","-6.28")),float(limit.get("upper","6.28"))))
        self.bounds=np.array(bounds).T
    def fk(self,q):
        T=np.eye(4)
        i=0
        for origin,kind,axis in self.chain:
            T=T@origin
            if kind=="fixed":continue
            if kind=="prismatic": T=T@transform(axis*q[i])
            else: T=T@transform([0,0,0],Rotation.from_rotvec(axis*q[i]).as_matrix())
            i+=1
        return T
    def solve(self,T,q):
        seed=np.clip(q,*self.bounds)
        def residual(v):
            M=self.fk(v)
            dr=Rotation.from_matrix(T[:3,:3].T@M[:3,:3]).as_rotvec()
            return np.r_[M[:3,3]-T[:3,3],.28*dr,.004*(v-seed)]
        sol=least_squares(residual,seed,bounds=self.bounds,max_nfev=100)
        err=residual(sol.x)
        if np.linalg.norm(err[:3])>.025 or np.linalg.norm(err[3:6])>.065:
            return None
        return sol.x
