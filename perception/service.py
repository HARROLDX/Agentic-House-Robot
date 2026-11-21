"""Headless, observation-only Grounding DINO + SAM2 + GraspNet service."""
import argparse
import os
from pathlib import Path
import sys
import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree
from scipy.ndimage import label as connected
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor
from household.wire import serve, receive, send

def unproject(depth,K):
    y,x=np.indices(depth.shape)
    return np.stack(((x-K[0,2])*depth/K[0,0],(y-K[1,2])*depth/K[1,1],depth),axis=-1)

def isolate_handle(mask,points):
    valid=mask & np.isfinite(points).all(axis=2)
    pts=points[valid]
    if len(pts)<80 or np.max(np.ptp(pts,axis=0))<.30:return mask
    # Text prompts can segment the entire drawer face. Fit its plane and retain
    # the connected foreground bar that protrudes towards the camera.
    rng=np.random.default_rng(4)
    sample=pts[rng.choice(len(pts),min(1800,len(pts)),replace=False)]
    best=0
    for _ in range(60):
        a,b,c=sample[rng.choice(len(sample),3,replace=False)]
        n=np.cross(b-a,c-a);norm=np.linalg.norm(n)
        if norm<1e-6:continue
        n/=norm
        if n@a>0:n=-n
        count=np.count_nonzero(abs((sample-a)@n)<.009)
        if count>best:best,normal,origin=count,n,a
    if best<len(sample)*.42:return mask
    dist=(pts-origin)@normal
    out=np.zeros_like(mask)
    out[valid]=(dist>.027)&(dist<.16)
    ids,num=connected(out)
    if not num:return mask
    k=1+np.argmax(np.bincount(ids[out])[1:])
    return ids==k if np.count_nonzero(ids==k)>40 else mask

class Perception:
    def __init__(self,data):
        models=data/"models"
        self.detector=AutoModelForZeroShotObjectDetection.from_pretrained(models/"grounding-dino-tiny",local_files_only=True).cuda().eval()
        self.detproc=AutoProcessor.from_pretrained(models/"grounding-dino-tiny")
        self.segmenter=Sam2Model.from_pretrained(models/"sam2.1-hiera-tiny").cuda().eval()
        self.samproc=Sam2Processor.from_pretrained(models/"sam2.1-hiera-tiny")
        base=data/"vendor/graspnet"
        sys.path[:0]=[str(base/x) for x in ["models","pointnet2","utils","knn"]]
        from graspnet import GraspNet,pred_decode
        self.graspnet=GraspNet(is_training=False).cuda().eval()
        weights=torch.load(models/"checkpoint-rs.tar",weights_only=True,map_location="cpu")
        self.graspnet.load_state_dict(weights["model_state_dict"])
        self.decode=pred_decode

    @torch.inference_mode()
    def segment(self,rgb,label):
        im=Image.fromarray(rgb)
        inputs=self.detproc(images=im,text=label.strip(".")+".",return_tensors="pt").to("cuda")
        output=self.detector(**inputs)
        det=self.detproc.post_process_grounded_object_detection(output,inputs.input_ids,threshold=.22,text_threshold=.18,target_sizes=[im.size[::-1]])[0]
        boxes=det["boxes"].detach().cpu().numpy()
        if len(boxes)==0: return [],[]
        seg=self.samproc(images=im,input_boxes=[boxes.tolist()],return_tensors="pt").to("cuda")
        result=self.segmenter(**seg,multimask_output=False)
        masks=self.samproc.post_process_masks(result.pred_masks.cpu(),seg.original_sizes.cpu())[0]
        return masks[:,0].numpy(),det["scores"].cpu().numpy()

    @torch.inference_mode()
    def grasps(self,points,mask):
        valid=np.isfinite(points).all(axis=-1)&(points[...,2]>.12)&(points[...,2]<2.2)
        target=points[mask&valid]
        if len(target)<60: return np.empty((0,17))
        cloud=points[valid]
        low,high=target.min(0)-.18,target.max(0)+.18
        local=cloud[((cloud>=low)&(cloud<=high)).all(1)]
        rng=np.random.default_rng(17)
        idx=rng.choice(len(local),20000,replace=len(local)<20000)
        batch=torch.as_tensor(local[idx],dtype=torch.float32,device="cuda")[None]
        pred=self.decode(self.graspnet({"point_clouds":batch}))[0].detach().cpu().numpy()
        if not len(pred): return pred
        dist=cKDTree(target).query(pred[:,13:16])[0]
        pred=pred[(dist<.022)&(pred[:,1]<.094)&(pred[:,1]>.012)]
        # Reject observed points in the palm and open fingers along the approach.
        scene=cloud[::3]
        keep=[]
        for p in pred[np.argsort(-pred[:,0])][:180]:
            q=(scene-p[13:16])@p[4:13].reshape(3,3)
            inside_z=np.abs(q[:,2])<p[2]/2
            forward=(q[:,0]>p[3]-.065)&(q[:,0]<p[3])
            fingers=forward&(np.abs(q[:,1])>p[1]/2)&(np.abs(q[:,1])<p[1]/2+.008)
            palm=(q[:,0]>p[3]-.085)&(q[:,0]<p[3]-.065)&(np.abs(q[:,1])<p[1]/2+.008)
            if np.sum(inside_z&(palm|fingers))<5: keep.append(p)
            if len(keep)>=24: break
        return np.asarray(keep,dtype=float).reshape(-1,17)

    def observe(self,req):
        masks,scores=self.segment(req["rgb"],str(req["label"]))
        points=unproject(req["depth"],req["K"])
        result=[]
        for i,(mask,score) in enumerate(zip(masks,scores)):
            if "handle" in str(req["label"]):
                mask=isolate_handle(mask,points);masks[i]=mask
            possible=mask & np.isfinite(points).all(axis=-1)&(points[...,2]>.1)&(points[...,2]<7)
            if possible.sum()<32: continue
            if "green" in str(req["label"]).lower().split():
                colors=req["rgb"][possible].astype(float)
                green=(colors[:,1]>1.12*colors[:,0])&(colors[:,1]>1.06*colors[:,2])
                if green.mean()<.18:continue
            p=points[possible]
            result.append((i,float(score),p))
        if "expected" in req:
            expected=np.asarray(req["expected"],float)
            # Keep identity during the last approach when another similar mask
            # enters the view. A miss prompts the agent to re-observe or search.
            result=[r for r in result if np.linalg.norm(np.median(r[2],axis=0)-expected)<float(req["gate"])]
        result.sort(key=lambda x:-x[1])
        if not result: return {"scores":np.empty(0)}
        centers=np.stack([np.median(p,axis=0) for _,_,p in result])
        # Robust estimate of a table's visible horizontal top is done in the base frame.
        out=dict(scores=[s for _,s,_ in result],centers=centers,target_points=result[0][2][::4],mask=masks[result[0][0]])
        if bool(req.get("grasp",False)): out["grasps"]=self.grasps(points,masks[result[0][0]])
        return out

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--socket",type=Path,required=True)
    args=parser.parse_args()
    model=Perception(Path(os.environ["HOUSE_DATA"]))
    with serve(args.socket) as listener:
        while True:
            con,_=listener.accept()
            with con:
                req=receive(con)
                try: result=model.observe(req)
                except Exception as exc:
                    import traceback
                    traceback.print_exc()
                    result={"error":str(exc)}
                send(con,**result)
