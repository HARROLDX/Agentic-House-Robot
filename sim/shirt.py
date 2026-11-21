"""A reduced-order cloth plant for a single transverse fold.

Thirteen inextensible transverse strips approximate the relatively stiff lateral
direction of the garment. Their centers are Verlet particles connected by
stretch constraints; the free length bends under gravity. Mattress friction,
layer contact and a finite-radius finger pinch couple the strip to the scene.
"""
import json
import numpy as np


class Shirt:
    half_width = np.array([.110,.110,.109,.108,.107,.105,.105,.106,.157,.176,.170,.104,.077])
    step_length = .027
    thickness = .004

    def __init__(self, stage, center, bed_top):
        from pxr import UsdGeom, Vt
        self.floor = float(bed_top)
        self.position = np.tile(np.array(center, dtype=float), (len(self.half_width), 1))
        self.position[:, 0] += (np.arange(len(self.position)) - (len(self.position)-1)/2)*self.step_length
        self.position[:, 2] = self.floor+self.thickness
        self.previous = self.position.copy()
        self.pinch = None
        self.offset = np.zeros(3)
        self.awake = False
        self.last_gap = .10
        self.bed_bounds = (-7.06,-5.29,1.28,2.80)
        self.slices = np.array([-1.,-.78,-.54,-.30,0.,.30,.54,.78,1.])
        self.mesh = UsdGeom.Mesh.Define(stage,"/World/BedShirt")
        self.mesh.CreateSubdivisionSchemeAttr("none")
        self.mesh.CreateDoubleSidedAttr(True)
        faces, colors = [], []
        for row in range(len(self.position)-1):
            for col in range(len(self.slices)-1):
                a=row*len(self.slices)+col
                faces.extend((a,a+len(self.slices),a+len(self.slices)+1,a+1))
                # Dyed hem and contrasting shoulder seam are visible from either side.
                color=(.62,.010,.32)
                if row==0: color=(.007,.68,.76)
                if row==10 and 2<=col<=5: color=(.98,.57,.006)
                if (row in (8,9) and col in (0,7)):color=(.34,.008,.18)
                colors.append(color)
        self.mesh.CreateFaceVertexCountsAttr([4]*len(colors))
        self.mesh.CreateFaceVertexIndicesAttr(faces)
        self.mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.uniform).Set(Vt.Vec3fArray.FromNumpy(np.array(colors,np.float32)))
        self.points_attr=self.mesh.CreatePointsAttr()
        self.dirty=True
        self.render()

    def vertices(self):
        pts=np.repeat(self.position[:,None,:],len(self.slices),axis=1)
        pts[:,:,1]+=self.half_width[:,None]*self.slices[None,:]
        # V-shaped neckline at the shoulder end of the shirt.
        last_dir=self.position[-1]-self.position[-2]
        pts[-1]-=(1-np.minimum(1.,abs(self.slices)/.55))[:,None]*.92*last_dir
        return pts

    def render(self):
        if not self.dirty:return
        from pxr import Vt
        self.points_attr.Set(Vt.Vec3fArray.FromNumpy(self.vertices().reshape(-1,3).astype(np.float32)))
        self.dirty=False

    def advance(self, hand, gap, dt):
        if self.pinch is None and gap<.041 and self.last_gap>=.041:
            dist=np.linalg.norm(self.position-hand,axis=1)
            k=int(np.argmin(dist))
            if dist[k]<.037:
                self.pinch=k
                self.offset=self.position[k]-hand
                self.awake=True
        if gap>.060:
            self.pinch=None
        self.last_gap=gap
        if not self.awake:return
        self.dirty=True
        p=self.position
        old=p.copy()
        p+=.93*(p-self.previous)
        p[:,2]-=9.81*dt*dt
        # Static friction on supported strips retains the lower ply during a fold.
        lo,hi,ylo,yhi=self.bed_bounds
        supported=(old[:,0]>=lo)&(old[:,0]<=hi)&(old[:,1]>=ylo)&(old[:,1]<=yhi)
        floor=np.where(supported,self.floor+self.thickness,self.thickness)
        support_floor=floor.copy()
        for _ in range(8):
            # Shear resists longitudinal rows sliding parallel to the hem.
            for parity in (0,1):
                i=np.arange(parity,len(p)-1,2);j=i+1
                d=p[j]-p[i]; length=np.maximum(1e-9,np.linalg.norm(d,axis=1))
                correction=.5*((length-self.step_length)/length)[:,None]*d
                correction[:,1]+=.25*(d[:,1]-2*correction[:,1])
                p[i]+=correction;p[j]-=correction
            # Soft bending stiffness regularizes neighboring strips. The sharp
            # crease can still close because this is compliant, not a length lock.
            i=np.arange(len(p)-2);j=i+2
            d=p[j]-p[i];length=np.maximum(1e-9,np.linalg.norm(d,axis=1))
            bend=.014*((length-2*self.step_length)/length)[:,None]*d
            p[:-2]+=bend;p[2:]-=bend
            # Resolve contact from below, using the order at the preceding time
            # step. The lower ply stays on its support and layers cannot cross.
            floor=support_floor.copy()
            for upper in np.argsort(old[:,2]):
                eligible=(abs(np.arange(len(p))-upper)>1)&(old[:,2]<old[upper,2]-.001)
                overlap=eligible&(abs(p[:,0]-p[upper,0])<.88*self.step_length)&(abs(p[:,1]-p[upper,1])<.09)
                if overlap.any():
                    floor[upper]=max(floor[upper],np.max(p[overlap,2])+1.8*self.thickness)
            p[:,2]=np.maximum(p[:,2],floor)
            sticking=(old[:,2]<floor+.001)&(p[:,2]<floor+.001)
            p[sticking,:2]=.85*old[sticking,:2]+.15*p[sticking,:2]
            if self.pinch is not None:p[self.pinch]=hand+self.offset
        self.previous=old
        if self.pinch is None and np.max(abs(p-old))<1e-6:
            self.awake=False

    def log(self, ep, t, hand, gap):
        with (ep/"shirt-physics.jsonl").open("a") as f:
            f.write(json.dumps(dict(t=t,strips=self.position.round(5).tolist(),
                                    hand=np.asarray(hand).round(5).tolist(),jaw_m=float(gap),
                                    pinch=self.pinch,bed_top=self.floor,bed_bounds=self.bed_bounds))+"\n")
