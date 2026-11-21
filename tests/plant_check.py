import json, sys
from pathlib import Path
from PIL import Image
import numpy as np
from household.wire import connect,send,receive

def main():
    ep=Path(sys.argv[1])
    rows=[]
    with connect(ep/"plant.sock") as plant,connect(ep/"slam.sock") as slam:
        for i in range(48):
            send(plant,v=.22 if i>=24 else 0.,w=0.,rgb=i in (4,47))
            x=receive(plant)
            send(slam,start=x["start"],imu=x["imu"],scan=x["scan"])
            y=receive(slam)
            if "rgb" in x:
                Image.fromarray(x["rgb"]).save(ep/f"camera-{i}.jpg")
                np.savez_compressed(ep/f"camera-{i}.npz",rgb=x["rgb"],depth=x["depth"],K=x["K"])
            row=dict(i=i,scan=len(x["scan"]),g=float(np.linalg.norm(x["imu"][-1,1:4])),pose=y.get("pose",np.array([])).tolist())
            rows.append(row)
            print(row,flush=True)
    (ep/"plant-smoke.json").write_text(json.dumps(rows))
    if not rows[-1]["pose"] or np.linalg.norm(np.array(rows[-1]["pose"][:2])-rows[23]["pose"][:2])<.10:
        raise RuntimeError("physical wheel motion did not generate sufficient FAST-LIO odometry")


if __name__ == "__main__":
    main()
