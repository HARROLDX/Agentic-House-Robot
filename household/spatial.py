"""Evaluate metric predicates from time-stamped RGB-D observations."""
import numpy as np
from scipy.spatial import ConvexHull,QhullError
from household.navigation import act

def relation(mapping,subject,reference,predicate):
    if predicate not in ("on","in","near"):raise ValueError("supported predicates are on, in and near")
    missing={"state":"unknown","predicate":predicate,"reason":"two segmented depth observations required"}
    if not subject or not reference or "points" not in subject or "points" not in reference:return missing
    obj=act(mapping.base(subject["stamp"]),subject["points"])
    # Compare both observations in the base frame of the support observation.
    obj=act(np.linalg.inv(mapping.base(reference["stamp"])),obj)
    ref=np.asarray(reference["points"])
    center=np.median(obj,axis=0)
    if predicate=="near":
        distance=float(np.linalg.norm(center[:2]-np.median(ref,axis=0)[:2]))
        return {"state":"consistent" if distance<.75 else "contradicted","predicate":predicate,"distance_m":distance}
    surface=float(reference["base"][2])
    patch=ref[np.abs(ref[:,2]-surface)<.045]
    if len(patch)<8:return missing
    try:hull=ConvexHull(patch[:,:2])
    except QhullError:return missing
    outside=float(np.max(hull.equations[:,:2]@center[:2]+hull.equations[:,-1]))
    bottom=float(np.quantile(obj[:,2],.06))
    gap=bottom-surface
    compatible=abs(gap)<.075 if predicate=="on" else (center[2]<surface+.015 and bottom>np.min(ref[:,2])-.08)
    return {"state":"consistent" if outside<.035 and compatible else "contradicted",
            "predicate":predicate,"outside_edge_m":round(outside,3),"base_to_surface_m":round(gap,3),
            "subject_stamp":subject["stamp"],"reference_stamp":reference["stamp"]}
