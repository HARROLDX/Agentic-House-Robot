"""Isaac Sim 5.1 physical plant. Policy inputs contain only sensor and joint observations."""
import argparse
import os
from pathlib import Path
import json
import math
import numpy as np
from isaacsim import SimulationApp

parser=argparse.ArgumentParser()
parser.add_argument("--spawn",nargs=3,type=float,default=[2.5,-.2,0.])
args=parser.parse_args()
app=SimulationApp({"headless":True, "multi_gpu":False,"active_gpu":0,"physics_gpu":0,
    "width":640,"height":480,"renderer":"RayTracedLighting","anti_aliasing":0,"disable_viewport_updates":True})
from pxr import Gf, UsdGeom, UsdLux, UsdPhysics
import omni.kit.commands
import omni.usd
from omni.physx import get_physx_scene_query_interface
from isaacsim.core.api import World
from isaacsim.core.prims import SingleArticulation, SingleXFormPrim
from isaacsim.core.utils.extensions import enable_extension
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.sensors.camera import Camera
from isaacsim.sensors.physics import IMUSensor
from scipy.spatial.transform import Rotation
from household.wire import serve,receive,send

EP=Path("/episode")
ASSETS=Path("/data/assets")
DT=.01
os.chdir(EP)
enable_extension("isaacsim.asset.importer.urdf")
app.update()
world=World(stage_units_in_meters=1.,physics_dt=DT,rendering_dt=.05)
stage=omni.usd.get_context().get_stage()
def reference(path,asset):
    prim=stage.DefinePrim(path,"Xform")
    prim.GetReferences().AddReference(str(asset))
    return prim

custom_scene = os.environ.get("HOUSE_SCENE_NAME")
reference("/World/House", Path("/house-scene") / custom_scene if custom_scene else ASSETS / "house.usdc")
light=UsdLux.DomeLight.Define(stage,"/World/Light")
light.CreateIntensityAttr(1100.)
sun=UsdLux.DistantLight.Define(stage,"/World/Sun")
sun.CreateIntensityAttr(1700.)
sun.AddRotateXYZOp().Set((30,20,0))
from isaacsim.core.api.objects import FixedCuboid
world.scene.add(FixedCuboid("/World/Subfloor",name="subfloor",position=np.array([0.,0.,-.07]),scale=np.array([28.,22.,.07]),color=np.array([.48,.46,.44])))
scenario=os.environ.get("HOUSE_SCENARIO","standard")
if not custom_scene:
    bottle=reference("/World/Mustard",ASSETS/"bottle.usdc")
    scene_seed=os.environ.get("HOUSE_SCENE_SEED","")
    rng=np.random.default_rng(int(scene_seed)) if scene_seed else None
    bottle_positions={"standard":[5.83,.95,.94],"desk":[-9.02,1.99,.86],"floor":[-8.40,1.78,.105]}
    if scenario in ("level-desk","level-nightstand"):
        # A book brings the existing nightstand's support surface level with the
        # reading desk. Both possible placements contain the same furniture and book.
        from furniture import box
        bounds=UsdGeom.BBoxCache(0,["default","render","proxy"])
        def height(name):
            prim=stage.GetPrimAtPath("/World/House/"+name)
            return bounds.ComputeWorldBound(prim).ComputeAlignedRange().GetMax()[2]
        desk_top=height("ReadingDesk_01_001")
        side_top=height("NightStand_01_001")
        box(stage,"/World/BedsideBook",[-7.94,2.93,(desk_top+side_top)/2],
            [.30,.25,desk_top-side_top],(.29,.12,.11))
        bottle_positions["level-desk"]=[-9.02,1.99,desk_top+.117]
        bottle_positions["level-nightstand"]=[-7.94,2.93,desk_top+.117]
    bottle_initial=bottle_positions["standard" if scenario == "shirt" else scenario]
    if rng is not None:
        bottle_initial[:2]=(np.asarray(bottle_initial[:2])+rng.uniform(-.045,.045,2)).tolist()
    UsdGeom.Xformable(bottle).AddTranslateOp().Set(Gf.Vec3d(*bottle_initial))
    from furniture import add as add_furniture
    drawer,trash,drawer_closed,bin_center=add_furniture(stage, rng.uniform(-.07,.07,2) if rng is not None else np.zeros(2))
_,ic=omni.kit.commands.execute("URDFCreateImportConfig")
ic.merge_fixed_joints=False
ic.fix_base=False
ic.self_collision=False
ic.import_inertia_tensor=True
ic.default_drive_strength=550.
ic.default_position_drive_damping=55.
ok,root=omni.kit.commands.execute("URDFParseAndImportFile",urdf_path=str(ASSETS/"fetch.urdf"),import_config=ic)
if not ok: raise RuntimeError("Fetch URDF import failed")
def prim_named(name):
    return next(str(p.GetPath()) for p in stage.Traverse() if p.GetName()==name and str(p.GetPath()).startswith(root))
base_path=prim_named("base_link")
gripper_prim=stage.GetPrimAtPath(prim_named("gripper_link"))
root_art=next(str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI) and str(p.GetPath()).startswith(root))
robot=world.scene.add(SingleArticulation(prim_path=root_art,name="fetch"))
base=SingleXFormPrim(prim_path=base_path,name="fetch_base",reset_xform_properties=False)
wheel_names=["l_wheel_joint","r_wheel_joint"]
for joint in wheel_names:
    prim=stage.GetPrimAtPath(prim_named(joint))
    drive=UsdPhysics.DriveAPI.Apply(prim,"angular")
    drive.CreateStiffnessAttr(0.)
    drive.CreateDampingAttr(48.)
    drive.CreateMaxForceAttr(65.)
for joint in ("l_gripper_finger_joint","r_gripper_finger_joint","torso_lift_joint"):
    drive=UsdPhysics.DriveAPI.Apply(stage.GetPrimAtPath(prim_named(joint)),"linear")
    drive.CreateStiffnessAttr(18000.)
    drive.CreateDampingAttr(600.)
    drive.CreateMaxForceAttr(45. if "finger" in joint else 2000.)
lidar_offset=np.array([-.28,0.,1.62])
imu=IMUSensor(prim_path=base_path+"/MappingIMU",translation=lidar_offset,dt=DT)
# ROS optical frame (right, down, forward), expressed in base metres.
optical_axes=np.array([[0,0,1],[-1,0,0],[0,-1,0]])
r_base_cam=Rotation.from_euler("y",24,degrees=True).as_matrix()@optical_axes
cam_pos=np.array([.28,0.,1.22])
cam=Camera(prim_path=base_path+"/RGBD",resolution=(640,480),frequency=20)
cam_q=Rotation.from_matrix(r_base_cam).as_quat()[[3,0,1,2]]
cam.set_local_pose(translation=cam_pos,orientation=cam_q,camera_axes="ros")
cam.set_clipping_range(.035,24.0)
cam.set_focal_length(2.2)
cam.set_horizontal_aperture(3.8)
cam.set_vertical_aperture(2.85)
world.reset()
robot.initialize()
imu.initialize()
cam.initialize()
cam.add_distance_to_image_plane_to_frame()
names=robot.dof_names
print("FETCH",root_art,base_path,names,flush=True)
def ix(n): return names.index(n)
wheel_ids=np.array([ix(n) for n in wheel_names])
q=robot.get_joint_positions().copy()
initial={"torso_lift_joint":.20,"shoulder_pan_joint":1.29,"shoulder_lift_joint":.9,
         "upperarm_roll_joint":0.,"elbow_flex_joint":-1.65,"forearm_roll_joint":0.,
         "wrist_flex_joint":.85,"wrist_roll_joint":0.,"l_gripper_finger_joint":.045,"r_gripper_finger_joint":.045}
for n,val in initial.items(): q[ix(n)]=val
arm_ids=np.array([j for j in range(len(names)) if j not in wheel_ids])
robot.set_joint_positions(q)
robot.set_world_pose(position=np.array([*args.spawn[:2],.065]),orientation=np.array([np.cos(args.spawn[2]/2),0,0,np.sin(args.spawn[2]/2)]))
q_target=q.copy()
def command(v,w):
    robot.apply_action(ArticulationAction(joint_positions=q_target[arm_ids],joint_indices=arm_ids))
    robot.apply_action(ArticulationAction(joint_velocities=np.array([v-w*.18738,v+w*.18738])/.0553,joint_indices=wheel_ids))
for k in range(140):
    command(0.,0.)
    world.step(render=k%10==0)
# Validate the prescribed start after physics settles, before exposing any sensor socket.
# This record belongs to the experiment harness. It never enters the policy packet.
settled_pos,settled_quat=base.get_world_pose()
R0=Rotation.from_quat(settled_quat[[1,2,3,0]]).as_matrix()
yaw0=math.atan2(R0[1,0],R0[0,0])
delta=yaw0-args.spawn[2]
initial_check={"xy_error_m":float(np.linalg.norm(settled_pos[:2]-args.spawn[:2])),
               "base_z_m":float(settled_pos[2]),"up_z":float(R0[2,2]),
               "yaw_error_rad":abs(math.atan2(math.sin(delta),math.cos(delta)))}
(EP/"initial-pose.json").write_text(json.dumps(initial_check,indent=2))
if initial_check["xy_error_m"]>.12 or abs(settled_pos[2])>.08 or R0[2,2]<.96 or initial_check["yaw_error_rad"]>.15:
    raise RuntimeError("invalid settled initial pose: "+str(initial_check))
rays=get_physx_scene_query_interface()
shirt=None
shirt_capture=None
if scenario == "shirt":
    from shirt import Shirt
    # The mattress height comes from the physical house mesh at the garment center.
    center=(-6.15,1.47,0.)
    hit=rays.raycast_closest((center[0],center[1],1.60),(0.,0.,-1.),2.)
    if not hit["hit"] or not .5<float(hit["position"][2])<.8:
        raise RuntimeError("bed mattress collision surface missing")
    shirt=Shirt(stage,center,hit["position"][2])
    if scenario=="shirt" and os.environ.get("HOUSE_OBSERVER")=="1":
        from tools.visualization.shirt_capture import ShirtCapture
        shirt_capture=ShirtCapture(EP)
    finger_ids=[ix("l_gripper_finger_joint"),ix("r_gripper_finger_joint")]
    def shirt_contact():
        hand=np.array(omni.usd.get_world_transform_matrix(gripper_prim).ExtractTranslation())
        gap=float(robot.get_joint_positions()[finger_ids].sum())
        return hand,gap
# A 16-ring 3D spinning sensor; each slice is cast at its own physics time.
rings=np.deg2rad(np.linspace(-65,16,16))
azimuths=np.arange(240)*2*math.pi/240
angles=np.stack(np.broadcast_arrays(azimuths[:,None],rings[None,:]),-1)
dirs=np.stack([np.cos(angles[...,0])*np.cos(angles[...,1]),np.sin(angles[...,0])*np.cos(angles[...,1]),np.sin(angles[...,1])],axis=-1)
def body_pose():
    pos,wxyz=base.get_world_pose()
    return np.array(pos),Rotation.from_quat(wxyz[[1,2,3,0]]).as_matrix()
def ray_slice(idx):
    pos,R=body_pose()
    origin=pos+R@lidar_offset
    start=idx*24
    local=dirs[start:start+24].reshape(-1,3)
    glob=local@R.T
    rows=[]
    for j,d in enumerate(glob):
        hit=rays.raycast_closest(tuple(origin),tuple(d),24.)
        if hit["hit"] and not str(hit["rigidBody"]).startswith(root):
            dist=hit["distance"]
            if .28<dist<24.:
                rows.append([*(local[j]*dist),j%16,(idx*DT)*1e6])
    return rows
def scan(v,w,want_rgb):
    start=world.current_time
    rows,imus=[],[]
    for i in range(10):
        command(v,w)
        rows.extend(ray_slice(i))
        world.step(render=False)
        if shirt is not None:
            shirt.advance(*shirt_contact(),DT)
        if want_rgb and i in (4,9):
            if shirt is not None:shirt.render()
            world.render()
        f=imu.get_current_frame(read_gravity=True)
        imus.append([world.current_time,*f["lin_acc"],*f["ang_vel"]])
    out=dict(start=start,scan=np.asarray(rows,dtype=np.float32).reshape(-1,5),imu=np.asarray(imus),
             joints=robot.get_joint_positions(),joint_names=names)
    if want_rgb:
        for _ in range(4): world.render()
        depth=cam.get_current_frame().get("distance_to_image_plane")
        rgb=cam.get_rgba()
        if depth is not None and len(rgb):
            out.update(depth=np.asarray(depth,dtype=np.float32).reshape(480,640),
                       rgb=np.ascontiguousarray(rgb[:,:,:3]),K=cam.get_intrinsics_matrix(),
                       cam_xyz=cam_pos,cam_R=r_base_cam)
    if shirt is not None:
        shirt.render()
        shirt.log(EP,world.current_time,*shirt_contact())
        if shirt_capture is not None:shirt_capture.sample(world,cam,*body_pose())
    return out
def evaluate():
    if custom_scene:
        return
    # Persist privileged simulator state for independent scoring only.
    xf=omni.usd.get_world_transform_matrix(bottle)
    pos,R=body_pose()
    carton=omni.usd.get_world_transform_matrix(trash)
    corners=np.array([list(carton.Transform(Gf.Vec3d(x,y,z))) for x in (-.5,.5) for y in (-.5,.5) for z in (-.5,.5)])
    hand=list(omni.usd.get_world_transform_matrix(gripper_prim).ExtractTranslation())
    with (EP/"evaluator.jsonl").open("a") as fp:
        fp.write(json.dumps(dict(t=world.current_time,bottle=list(xf.ExtractTranslation()),base=pos.tolist(),hand=hand,trash_min=corners.min(axis=0).tolist(),trash_max=corners.max(axis=0).tolist(),drawer_extension=float(drawer_closed[0]-omni.usd.get_world_transform_matrix(drawer).ExtractTranslation()[0]),trash=list(omni.usd.get_world_transform_matrix(trash).ExtractTranslation())))+"\n")

observer=None
if os.environ.get("HOUSE_OBSERVER")=="1" and scenario != "shirt":
    from tools.visualization.observer import Observer
    observer=Observer()
print("SCENE_READY",flush=True)
with serve(EP/"plant.sock") as listener:
    listener.settimeout(900)
    running=True
    while running:
        sock,_=listener.accept()
        with sock:
            while running:
                try: req=receive(sock)
                except EOFError: break
                if str(req.get("op",""))=="shutdown":
                    send(sock,closed=True); running=False; break
                if "tilt_deg" in req:
                    pitch=np.clip(float(req["tilt_deg"]),-10,72)
                    r_base_cam=Rotation.from_euler("y",pitch,degrees=True).as_matrix()@optical_axes
                    cam_q=Rotation.from_matrix(r_base_cam).as_quat()[[3,0,1,2]]
                    cam.set_local_pose(translation=cam_pos,orientation=cam_q,camera_axes="ros")
                for name,value in zip(req.get("names",[]),req.get("positions",[])):
                    q_target[ix(str(name))]=value
                v,w=np.clip(float(req.get("v",0.)),-.43,.43),np.clip(float(req.get("w",0.)),-1.1,1.1)
                out=scan(v,w,bool(req.get("rgb",False)))
                if len(out["scan"])<300: print("LOW_SCAN",float(out["start"]),len(out["scan"]),flush=True)
                if observer and (EP/"photo-request.json").exists():
                    observer.take(EP,world,*body_pose())
                evaluate()
                send(sock,**out)
app.close()
