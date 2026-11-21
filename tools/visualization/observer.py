"""Independent third-person camera for dedicated photography runs only."""
import json
import re
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


class Observer:
    def __init__(self):
        from isaacsim.sensors.camera import Camera
        self.camera=Camera(prim_path="/World/Observer",resolution=(1008,664),frequency=20)
        self.camera.initialize()
        self.camera.set_focal_length(2.9)
        self.camera.set_horizontal_aperture(4.0)
        self.camera.set_vertical_aperture(4.0*664/1008)
        self.camera.set_clipping_range(.035,30.)

    def take(self,ep,world,base_pos,base_R):
        request=ep/"photo-request.json"
        if not request.exists():return
        label=json.loads(request.read_text())["label"]
        if not re.fullmatch(r"[a-z0-9-]+",label):raise ValueError("invalid photograph label")
        out=ep/"observer";out.mkdir(exist_ok=True)
        frames={}
        for name,offset in [("profile",[.30,-1.95,1.08]),("front",[1.38,-1.72,1.36]),
                            ("left",[.60,1.93,1.20]),("shoulder",[-1.20,-1.48,1.86]),
                            ("wide",[-1.65,1.93,1.61])]:
            eye=base_pos+base_R@offset;aim=base_pos+base_R@[.28,0,.82]
            forward=aim-eye;forward/=np.linalg.norm(forward)
            right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right)
            down=np.cross(forward,right)
            quat=Rotation.from_matrix(np.column_stack([right,down,forward])).as_quat()[[3,0,1,2]]
            self.camera.set_world_pose(position=eye,orientation=quat,camera_axes="ros")
            for _ in range(12):world.render()
            pixels=self.camera.get_rgba()
            if pixels is None or not pixels.size:raise RuntimeError("observer render empty")
            filename=label+"-"+name+".jpg"
            Image.fromarray(np.asarray(pixels)[:,:,:3].astype("uint8")).save(out/filename,quality=96)
            frames[filename]={"eye":eye.tolist(),"aim":aim.tolist()}
        (out/(label+".json")).write_text(json.dumps({"sim_t":world.current_time,"views":frames},indent=2))
        request.unlink()
