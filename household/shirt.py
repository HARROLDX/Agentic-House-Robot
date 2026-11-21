"""Find the color-block shirt in RGB-D and fold its hem toward the shoulders."""
import math
import numpy as np
from scipy.ndimage import label, find_objects
from scipy.spatial.transform import Rotation
from household.navigation import act, transform


def garment(frame):
    rgb=frame["rgb"].astype(float)/255.
    r,g,b=rgb.transpose(2,0,1)
    depth=frame["depth"]
    valid=np.isfinite(depth)&(depth>.14)&(depth<3.0)
    pink=valid&(r>g+.105)&(b>g+.072)&(r>b*.92)
    labels,count=label(pink)
    if not count:return None
    def cloud(mask):
        v,u=np.where(mask);z=depth[v,u]
        K=frame["K"]
        camera=np.column_stack(((u-K[0,2])*z/K[0,0],(v-K[1,2])*z/K[1,1],z))
        return camera@frame["cam_R"].T+frame["cam_xyz"]

    counts=np.bincount(labels.ravel());counts[0]=0
    blobs=find_objects(labels)
    for k in np.argsort(counts)[::-1][:6]:
        if counts[k]<55:break
        component=labels==k
        pts=cloud(component)
        center=np.median(pts,axis=0)
        if not .40<center[2]<.96:continue
        v,u=blobs[k-1]
        pad=int(max(v.stop-v.start,u.stop-u.start)*.65)+8
        roi=np.zeros_like(valid)
        roi[max(v.start-pad,0):v.stop+pad,max(u.start-pad,0):u.stop+pad]=True
        near=roi&valid
        cyan=cloud(near&(g>r+.10)&(b>r+.12))
        gold=cloud(near&(r>b+.15)&(g>b+.10)&(r>=g))
        def trim(points):
            return points[(np.linalg.norm(points[:,:2]-center[:2],axis=1)<.28)&(abs(points[:,2]-center[2])<.12)]
        cyan,gold=trim(cyan),trim(gold)
        if len(cyan)<8:continue
        body=trim(cloud(near&pink))
        hem=np.median(cyan,axis=0)
        shoulder=np.median(gold,axis=0) if len(gold)>=8 else None
        return dict(body=body,hem=hem,shoulder=shoulder)
    return None


def observe(robot):
    return garment(robot.step(rgb=True,tilt_deg=43))


def fold_shirt(robot):
    if robot.held:raise RuntimeError("free gripper required for a fold")
    xy=robot.map.base()[:2,3]
    if np.linalg.norm(xy-robot.rooms["bedroom"])>2.3:
        raise RuntimeError("navigate to the bedroom before folding")
    if np.linalg.norm(robot.arm.fk(robot.armq())[:2,3])<.38:
        robot.stow()  # Leave the compact travel posture in the bedroom working area.
    start_yaw=robot.status()["yaw"]
    for delta in [0,-.8,.8,-1.6,1.6,-2.4,2.4,math.pi]:
        robot.face(start_yaw+delta)
        item=observe(robot)
        if item is not None and item["shoulder"] is not None:break
    else:raise RuntimeError("could not resolve the shirt hem and shoulder seam from RGB-D")
    center=act(robot.map.base(),(item["hem"]+item["shoulder"])/2)
    direction=center[:2]-robot.map.base()[:2,3]
    distance=np.linalg.norm(direction)
    if distance>.71:
        # Dock broadside to the length of the observed garment. A diagonal
        # approach to a bed corner can put the base footprint inside the mattress.
        seam=act(robot.map.base(),item["shoulder"])-act(robot.map.base(),item["hem"])
        normal=np.array([-seam[1],seam[0]])/np.linalg.norm(seam[:2])
        if normal@direction>0:normal=-normal
        for radius in (.69,.74,.79,.84):
            candidate=center[:2]+radius*normal
            try:route=robot.map.route(candidate,.11)
            except RuntimeError:continue
            robot.navigate(route[-1],tol=.055)
            break
        else:raise RuntimeError("no reachable working stance along the shirt")
    delta=center[:2]-robot.map.base()[:2,3]
    robot.face(math.atan2(delta[1],delta[0]))
    item=observe(robot)
    if item is None or item["shoulder"] is None:raise RuntimeError("shirt occluded at the bed")
    hem=item["hem"];shoulder=item["shoulder"]
    axis=shoulder-hem
    axis[2]=0.
    span=np.linalg.norm(axis)
    if not .18<span<.43:raise RuntimeError(f"shirt is not laid out for a half-fold (seams {span:.3f} m apart)")
    axis/=span
    # Pinch the free edge, just beyond the center of its dyed trim.
    hem=hem-.009*axis
    goal=shoulder+.014*axis
    before=np.ptp(item["body"]@axis)
    # Pitch the grasp toward the mattress. A slight forward inclination keeps
    # the wrist above the bed and the fingers either side of the hem center.
    orientation=Rotation.from_euler("y",57,degrees=True).as_matrix()
    def pose(point, dz):
        target=point.copy()
        target[2]+=dz
        return transform(target,orientation)
    print("shirt RGB-D hem, shoulder, span",hem.round(3),shoulder.round(3),round(span,3),flush=True)
    robot.fingers(.10)
    robot.arm_to(pose(hem,.14))
    robot.arm_to(pose(hem,.016))
    robot.fingers(.0)
    for f,dz in ((.12,.10),(.43,.15),(.71,.12),(1.,.032)):
        robot.arm_to(pose((1-f)*hem+f*goal,dz))
    robot.fingers(.10)
    robot.arm_to(pose(goal,.15))
    robot.stow()
    # The two dyes can overlap after folding. Check the moved hem with respect
    # to the initially observed shoulder and the residual longitudinal extent.
    measurements=[]
    for _ in range(3):
        for __ in range(3):robot.step()
        after=observe(robot)
        if after is None:raise RuntimeError("could not see the garment after release")
        separation=float(np.linalg.norm(after["hem"][:2]-shoulder[:2]))
        ratio=float(np.ptp(after["body"]@axis)/before)
        measurements.append((separation,ratio,after["hem"].tolist()))
    settled=float(np.linalg.norm(np.ptp(np.array([m[2] for m in measurements]),axis=0)))
    folded=all(m[0]<.095 and .36<m[1]<.78 for m in measurements) and settled<.025
    return dict(folded=bool(folded),hem_to_shoulder_m=round(measurements[-1][0],4),
                length_ratio=round(measurements[-1][1],4),hem_motion_m=round(settled,4),
                observations=len(measurements))
