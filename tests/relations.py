"""Anchor reprojection, positive support, negative offset and missing-evidence cases."""
import numpy as np
from household.spatial import relation
from household.navigation import transform,act
class Frames:
    def base(self,t):return transform([t,0,0])
m=Frames()
x,y=np.meshgrid(np.linspace(-.3,.3,8),np.linspace(-.25,.25,8))
table=np.c_[x.ravel(),y.ravel(),np.full(x.size,.8)]
obj=table*.13+[0,0,.72]
support={"stamp":0,"base":[0,0,.8],"points":table}
seen={"stamp":1,"points":act(np.linalg.inv(m.base(1)),obj)}
assert relation(m,seen,support,"on")["state"]=="consistent"
assert relation(m,{**seen,"points":seen["points"]+[1,0,0]},support,"on")["state"]=="contradicted"
assert relation(m,None,support,"on")["state"]=="unknown"
print("3 spatial predicate checks passed")

# Exercise the same dispatch path used by robotctl while supplying only sensor records.
from household.robot import Robot
robot=Robot.__new__(Robot)
robot.map=m
robot.held=None
robot.memory={"bottle":seen,"bedroom/desk":support}
query={"skill":"decide_support","subject":"bottle","reference":"bedroom/desk","proposed":"move"}
assert robot.dispatch(query)["selected"]=="leave"
assert robot.dispatch({**query,"proposed":"inspect"})["selected"]=="inspect"
robot.memory["bottle"]={**seen,"points":seen["points"]+[1,0,0]}
assert robot.dispatch({**query,"proposed":"leave"})["selected"]=="move"
del robot.memory["bottle"]
assert robot.dispatch(query)["selected"]=="inspect"
print("Four public agent decision checks passed")
