"""Isaac-only household props. A contact-actuated drawer, a wastebasket and litter."""
from pxr import UsdGeom,UsdPhysics,Gf,PhysxSchema
import numpy as np

def box(stage,path,pos,scale,color,collision=True):
    b=UsdGeom.Cube.Define(stage,path)
    b.CreateSizeAttr(1)
    b.AddTranslateOp().Set(Gf.Vec3d(*pos))
    b.AddScaleOp().Set(Gf.Vec3f(*scale))
    b.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if collision:UsdPhysics.CollisionAPI.Apply(b.GetPrim())
    return b

def add(stage,carton_offset):
    # The cabinet opens towards -X. Its handle is a physical bar with a gap behind it.
    loc=np.array([6.8,-3.6,0.])
    wood=(.46,.26,.13)
    for name,center,size in [
        ("Left",(0,-.35,.45),(.6,.04,.9)),("Right",(0,.35,.45),(.6,.04,.9)),
        ("Bottom",(0,0,.23),(.6,.72,.46)),("Back",(.28,0,.47),(.04,.72,.90)),
        ("Top",(0,0,.91),(.64,.74,.04))]:
        box(stage,"/World/Cabinet/"+name,loc+center,size,wood)
    drawer=UsdGeom.Xform.Define(stage,"/World/Drawer")
    center=loc+[-.012,0,.68]
    drawer.AddTranslateOp().Set(Gf.Vec3d(*center))
    UsdPhysics.RigidBodyAPI.Apply(drawer.GetPrim())
    UsdPhysics.MassAPI.Apply(drawer.GetPrim()).CreateMassAttr(.7)
    for name,p,s,c in [
        ("Front",(-.295,0,0),(.04,.65,.38),(.59,.37,.21)),
        ("Tray",(-.01,0,-.16),(.55,.63,.03),wood),
        ("PostL",(-.335,-.08,.03),(.07,.018,.025),(.20,.20,.20)),
        ("PostR",(-.335,.08,.03),(.07,.018,.025),(.20,.20,.20)),
        ("Handle",(-.38,0,.03),(.019,.18,.024),(.13,.13,.13))]:
        box(stage,"/World/Drawer/"+name,p,s,c)
    joint=UsdPhysics.PrismaticJoint.Define(stage,"/World/Cabinet/Slide")
    joint.CreateBody1Rel().SetTargets([drawer.GetPath()])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*center))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0))
    joint.CreateAxisAttr("X")
    joint.CreateLowerLimitAttr(-.34)
    joint.CreateUpperLimitAttr(0.)
    PhysxSchema.PhysxJointAPI.Apply(joint.GetPrim()).CreateJointFrictionAttr(.5)
    # A passive damped rail dissipates contact impulses when the fingers release.
    rail=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),"linear")
    rail.CreateStiffnessAttr(0.)
    rail.CreateDampingAttr(28.)
    rail.CreateMaxForceAttr(45.)
    rail.CreateTargetVelocityAttr(0.)
    base=np.array([4.1,-1.5,0.])
    for name,p,s in [("Bottom",(0,0,.025),(.43,.44,.05)),("Back",(.20,0,.22),(.03,.44,.44)),
                     ("Front",(-.20,0,.22),(.03,.44,.44)),("SideL",(0,.21,.22),(.43,.03,.44)),
                     ("SideR",(0,-.21,.22),(.43,.03,.44))]:
        box(stage,"/World/Wastebasket/"+name,base+p,s,(.12,.33,.21))
    trash=box(stage,"/World/EmptyCarton",[3.3+carton_offset[0],.55+carton_offset[1],.036],[.105,.047,.067],(.55,.36,.17))
    UsdPhysics.RigidBodyAPI.Apply(trash.GetPrim())
    UsdPhysics.MassAPI.Apply(trash.GetPrim()).CreateMassAttr(.060)
    return drawer.GetPrim(),trash.GetPrim(),center,base
