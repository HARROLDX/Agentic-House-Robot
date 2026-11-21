"""Compare two box proposers on the *same* frozen RGB-D views and desk memory."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from tools.analysis.decision_snapshot import SameFrame
from tools.analysis.level_sensor import OFFSETS, sha
from household.navigation import Mapping, act, transform
from household.spatial import relation
from household.visual_grounding import ground_target
from scripts.benchmark import write
from scripts.evaluate import jsonlines

LABEL = "yellow mustard squeeze bottle"
METHODS = ("dino", "qwen")
VISIBILITY = {"visible", "absent", "uncertain"}


def cohort(study):
    plan = json.loads((study / "protocol.json").read_text())["trials"]
    rows = []
    for i, trial in enumerate(plan, 1):
        row = json.loads((study / f"{i:02d}-{trial['seed']}.json").read_text())
        if any(row[k] != v for k, v in trial.items()) or len(row["views"]) != len(OFFSETS):
            raise ValueError("capture differs from plan")
        rows.append(row)
    if len(rows) != 8 or len({r["episode"] for r in rows}) != len(rows):
        raise ValueError("expected eight distinct physics resets")
    return rows


def source_image(data, row, view):
    folder = data / "runs" / row["episode"] / "level-views"
    path = folder / view["image"]
    if sha(path) != view["image_sha256"]:
        raise ValueError("changed original image")
    return path


def blind(data, study, dest):
    dest.mkdir(exist_ok=False, parents=True)
    labels = {}
    for row in cohort(study):
        for v in row["views"]:
            if v is None:
                continue
            original = source_image(data, row, v)
            code = v["image_sha256"]
            shutil.copyfile(original, dest / (code+".png"))
            labels[code] = None
    write(dest/"labels.json", dict(labels=dict(sorted(labels.items()))))
    print("Original RGBs without episode or prediction information:",len(labels))


def label_check(data, study, path):
    review = json.loads(path.read_text())
    keys = set()
    for row in cohort(study):
        for v in row["views"]:
            if v is not None:
                source_image(data, row, v)
                keys.add(v["image_sha256"])
    if (set(review["labels"]) != keys or not all(v in VISIBILITY for v in review["labels"].values())
            or review.get("reviewed_without_predictions_or_truth") is not True):
        raise ValueError("provide sealed blind labels for every captured image")
    return review["labels"]


class BoxModels:
    def __init__(self, models):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor
        from household.visual_desk import DeskObserver
        self.torch = torch
        self.qwen = DeskObserver(models/"Qwen3-VL-8B-Instruct", device="cpu")
        self.detproc = AutoProcessor.from_pretrained(models/"grounding-dino-tiny",local_files_only=True)
        self.dino = AutoModelForZeroShotObjectDetection.from_pretrained(
            models/"grounding-dino-tiny",local_files_only=True).eval()
        self.samproc = Sam2Processor.from_pretrained(models/"sam2.1-hiera-tiny",local_files_only=True)
        self.sam = Sam2Model.from_pretrained(models/"sam2.1-hiera-tiny",local_files_only=True).eval()

    def dino_box(self, image):
        inputs=self.detproc(images=image, text=LABEL+".",return_tensors="pt")
        with self.torch.inference_mode():
            out=self.dino(**inputs)
        det=self.detproc.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=.22, text_threshold=.18, target_sizes=[image.size[::-1]])[0]
        boxes=det["boxes"].tolist()
        scores=det["scores"].tolist()
        if not boxes:
            return dict(choice="inspect", boxes=[], scores=[])
        j=int(np.argmax(scores))
        return dict(choice="point",box=boxes[j],boxes=boxes,scores=scores)

    def mask(self, image, box):
        inputs=self.samproc(images=image,input_boxes=[[box]],return_tensors="pt")
        with self.torch.inference_mode():
            out=self.sam(**inputs,multimask_output=False)
        masks=self.samproc.post_process_masks(out.pred_masks,inputs.original_sizes)[0]
        return np.asarray(masks[0,0],dtype=bool)


def record(points, stamp):
    # Match Robot.observe's camera-point stride, minimum size, median and memory sampling.
    points=points[::4]
    if len(points)<16:
        return None
    return dict(stamp=stamp,base=np.median(points,axis=0).tolist(),
                points=points[::max(1,int(np.ceil(len(points)/384)))].round(4).tolist())


def infer_view(model, data, row, view, output):
    img_path=source_image(data,row,view)
    raw=img_path.parent/view["packet"]
    if sha(raw)!=view["packet_sha256"]:
        raise ValueError("changed synchronized depth packet")
    with np.load(raw,allow_pickle=False) as x:
        from perception.service import unproject
        depth=x["depth"]
        points=unproject(depth,x["K"])
        cam=transform(x["cam_xyz"],x["cam_R"])
    with Image.open(img_path) as src:
        im=src.convert("RGB")
    if im.size!=depth.shape[::-1]:
        raise ValueError("RGB/depth dimensions differ")
    responses={"dino":model.dino_box(im),"qwen":ground_target(model.qwen,im,LABEL,"bottle")}
    for method, proposal in responses.items():
        proposal["record"]=None
        if proposal["choice"]!="point":
            continue
        mask=model.mask(im,proposal["box"])
        possible=mask & np.isfinite(points).all(axis=-1) & (depth>.1) & (depth<7)
        path=output/f"{view['image_sha256']}-{method}.png"
        Image.fromarray(mask.astype("uint8")*255).save(path)
        proposal.update(mask=path.name, mask_sha256=sha(path), depth_pixels=int(possible.sum()),
                        record=record(act(cam,points[possible]),view["pose_stamp"]))
    return responses


def infer(data, study, labels):
    label_check(data,study,labels)
    root=study/"inference"
    root.mkdir(exist_ok=True)
    lock_path=root/"input.json"
    locked=dict(protocol_sha256=sha(study/"protocol.json"), visibility_sha256=sha(labels),
                source_sha256=sha(Path(__file__)),device="cpu",target=LABEL)
    if lock_path.exists() and json.loads(lock_path.read_text())!=locked:
        raise ValueError("inputs changed after inference started")
    write(lock_path,locked)
    models=BoxModels(data/"models")
    for row in cohort(study):
        for v in row["views"]:
            if v is None:
                continue
            path=root/f"{row['seed']}-{v['slot']}.json"
            if path.exists():
                if json.loads(path.read_text())["image_sha256"]!=v["image_sha256"]:
                    raise ValueError("existing inference used another image")
                continue
            res=infer_view(models,data,row,v,root)
            write(path,dict(image_sha256=v["image_sha256"],packet_sha256=v["packet_sha256"],
                            pose_stamp=v["pose_stamp"],methods=res))
            print("VIEW", row["seed"],v["slot"],flush=True)


def first_valid(views, method):
    for item in views:
        if item is not None and item["methods"][method]["record"] is not None:
            return item
    return None


def grade(mapper, desk, phy, truth_on_desk, views, method, desk_is_target):
    selected=first_valid(views,method)
    if selected is None:
        return dict(selected=None, identity=False, relation="unknown", joint=False, joint_with_reference=False)
    sr=selected["methods"][method]["record"]
    estimate=act(mapper.base(sr["stamp"]),sr["base"])
    sample=min(phy,key=lambda p:abs(p["t"]-sr["stamp"]))
    gap=abs(sample["t"]-sr["stamp"])
    if gap>.2:
        raise ValueError("no sufficiently close physical timestamp")
    error=float(np.linalg.norm(estimate-np.asarray(sample["bottle"])))
    rel=relation(mapper,sr,desk,"on")
    good_relation=rel["state"]==("consistent" if truth_on_desk else "contradicted")
    good=bool(error<=.15 and good_relation)
    unregistered=relation(SameFrame(),sr,desk,"on")
    expectation="consistent" if truth_on_desk else "contradicted"
    height_only=footprint_only=None
    if "base_to_surface_m" in rel:
        # Recompute from original observations to avoid reclassifying rounded diagnostic values.
        in_desk=act(np.linalg.inv(mapper.base(desk["stamp"])),act(mapper.base(sr["stamp"]),sr["points"]))
        height_only=bool(abs(np.quantile(in_desk[:,2],.06)-desk["base"][2])<.075)
        from scipy.spatial import ConvexHull
        support=np.asarray(desk["points"])
        hull=ConvexHull(support[abs(support[:,2]-desk["base"][2])<.045,:2])
        outside=np.max(hull.equations[:,:2]@np.median(in_desk[:,:2],axis=0)+hull.equations[:,-1])
        footprint_only=bool(outside<.035)
    return dict(selected=selected["slot"],chosen_visibility=selected["visibility"],error_m=error,
                stamp_delta_s=gap, identity=bool(error<=.15), relation=rel["state"], evid=rel,
                unregistered_evidence=unregistered,
                unregistered_joint=bool(error<=.15 and unregistered["state"]==expectation),
                height_only=height_only,footprint_only=footprint_only,
                height_only_joint=bool(error<=.15 and height_only==truth_on_desk),
                footprint_only_joint=bool(error<=.15 and footprint_only==truth_on_desk),
                label_correct=good_relation,joint=good,joint_with_reference=bool(good and desk_is_target),
                visibly_grounded=bool(good and desk_is_target and selected["visibility"]=="visible"))



def score(data, study, labels):
    from pxr import Usd,UsdGeom
    from scripts.evaluate import score as physics_score
    visibility=label_check(data,study,labels)
    locked=json.loads((study/"inference/input.json").read_text())
    if sha(labels)!=locked["visibility_sha256"]:
        raise ValueError("visibility annotations changed after inference")
    stage=Usd.Stage.Open(str(data/"assets/house.usdc"))
    rng=UsdGeom.BBoxCache(0,["default","render","proxy"]).ComputeWorldBound(
        stage.GetPrimAtPath("/House/ReadingDesk_01_001")).ComputeAlignedRange()
    lo,hi=np.asarray(rng.GetMin()),np.asarray(rng.GetMax())
    reports=[]
    for row in cohort(study):
        ep=data/"runs"/row["episode"]
        if any(sha(ep/n)!=d for n,d in row["logs"].items()):
            raise ValueError("changed physics or sensor history")
        phy=jsonlines(ep/"evaluator.jsonl")
        physical=physics_score(data,ep)
        truth=bool(physical["initially_on_desk"])
        positions=np.array([r["bottle"] for r in phy])
        displacement=float(np.linalg.norm(positions-positions[0],axis=1).max())
        if (truth!=(row["scenario"]=="level-desk") or displacement>.035
                or (not truth and np.any(abs(positions[0]-[-7.94,2.93,.8393])>[.11,.10,.04]))):
            raise ValueError("invalid assigned equal-height initial support or object displacement")
        mapping=Mapping(row["spawn"])
        with np.load(ep/"state.npz",allow_pickle=False) as x:
            mapping.raw=dict(zip(x["times"],x["poses"]))
            mapping.corrections=dict(zip(x["ctimes"],x["corrections"]))
        desk=row["desk"]
        ref_check={"target":False}
        if desk is not None:
            center=act(mapping.base(desk["stamp"]),desk["base"])
            xy=float(np.linalg.norm(np.maximum(np.maximum(lo[:2]-center[:2],center[:2]-hi[:2]),0)))
            dz=float(abs(center[2]-hi[2]))
            ref_check=dict(center=center.tolist(),outside_xy_m=xy,dz_m=dz,target=bool(xy<=.06 and dz<=.10))
        views=[]
        for v in row["views"]:
            if v is None:
                views.append(None);continue
            rec=json.loads((study/"inference"/f"{row['seed']}-{v['slot']}.json").read_text())
            if v["image_sha256"]!=rec["image_sha256"]:
                raise ValueError("inference image mismatch")
            views.append(dict(slot=v["slot"],visibility=visibility[v["image_sha256"]],**rec))
        outcomes={}
        for method in METHODS:
            outcomes[method]={name:grade(mapping,desk,phy,truth,seq,method,ref_check["target"])
                              for name,seq in (("first",views[:1]),("search",views))}
            per_view=[grade(mapping,desk,phy,truth,[v],method,ref_check["target"]) for v in views]
            outcomes[method]["per_view"]=per_view
            outcomes[method]["relation_conflict"]=len({v["relation"] for v in per_view}-{"unknown"})>1
        reports.append(dict(seed=row["seed"],episode=row["episode"],scenario=row["scenario"],
                            initial_phys_xyz=positions[0].tolist(),max_displacement_m=displacement,
                            visibility=[v["visibility"] if v else "missing" for v in views],
                            desk_check=ref_check,methods=outcomes))
    summary={m:{w:{metric:sum(bool(r["methods"][m][w].get(metric)) for r in reports)
                       for metric in ("identity","label_correct","joint","joint_with_reference","height_only_joint",
                                      "footprint_only_joint","unregistered_joint","visibly_grounded")}
                for w in ("first","search")} for m in METHODS}
    write(study/"report.json",dict(assigned=len(reports),summary=summary,episodes=reports,
                                  visibility_sha256=sha(labels),protocol_sha256=sha(study/"protocol.json")))
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["blind","infer","score"])
    for k in ("data","study","artifact"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    if a.mode=="blind":
        blind(a.data,a.study,a.artifact)
    elif a.mode=="infer":
        infer(a.data,a.study,a.artifact)
    else:
        score(a.data,a.study,a.artifact)
