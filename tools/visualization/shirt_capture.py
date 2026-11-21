"""Two RGB views sampled without stepping the physics clock between cameras."""
import json
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


class ShirtCapture:
    def __init__(self, ep):
        from isaacsim.sensors.camera import Camera
        self.camera=Camera(prim_path="/World/FoldObserver",resolution=(768,512),frequency=20)
        self.camera.initialize()
        self.camera.set_focal_length(2.6)
        self.camera.set_horizontal_aperture(4.)
        self.camera.set_vertical_aperture(4.*512/768)
        self.camera.set_clipping_range(.035,30.)
        self.directory=ep/"shirt-film"
        self.directory.mkdir(exist_ok=True)
        self.next=0.
        self.count=0

    def sample(self, world, cam, pos, R):
        if world.current_time+.0001<self.next:return
        self.next=world.current_time+.50
        if np.linalg.norm(pos[:2]-[-6.15,1.47])<1.9:
            eye=np.array([-4.66,-.22,1.97]);target=np.array([-6.13,1.00,.76])
        else:
            eye=pos+R@[-1.31,-1.42,1.74];target=pos+R@[.24,0,.72]
        forward=target-eye;forward/=np.linalg.norm(forward)
        right=np.cross(forward,[0.,0.,1.]);right/=np.linalg.norm(right)
        q=Rotation.from_matrix(np.column_stack([right,np.cross(forward,right),forward])).as_quat()[[3,0,1,2]]
        self.camera.set_world_pose(position=eye,orientation=q,camera_axes="ros")
        for _ in range(4):world.render()
        record={"t":round(float(world.current_time),3)}
        devices=(("first",cam),("third",self.camera))
        for label,device in devices:
            native=device.get_current_frame()
            clock=native.get("rendering_frame")
            if not isinstance(clock,dict) or "referenceTimeNumerator" not in clock:
                return  # Observer is still warming up.
            record[label+"_reference_clock"]=[int(clock["referenceTimeNumerator"]),int(clock["referenceTimeDenominator"])]
            record[label+"_rendering_time"]=float(native["rendering_time"])
        if (record["first_reference_clock"]!=record["third_reference_clock"] or
                abs(record["first_rendering_time"]-record["third_rendering_time"])>1e-6):
            return
        for label,device in devices:
            pixels=np.asarray(device.get_rgba())
            if pixels.ndim!=3:raise RuntimeError("empty clothing capture: "+label)
            path=self.directory/f"{label}-{self.count:04}.jpg"
            Image.fromarray(pixels[:,:,:3].astype("uint8")).save(path,quality=90)
            record[label]=path.name
        with (self.directory/"pairs.jsonl").open("a") as f:f.write(json.dumps(record)+"\n")
        self.count+=1
