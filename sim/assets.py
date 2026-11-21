"""Convert the AWS Gazebo small house into a local USD with its static collision geometry."""
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import collada
import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdPhysics, Vt

DATA = Path(os.environ["HOUSE_DATA"])
OUT = DATA / "assets"
HOUSE = DATA / "vendor/house"
FETCH = DATA / "vendor/fetch/fetch_description"

def material(stage, path, texture, color):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    diffuse = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    diffuse.Set(Gf.Vec3f(*color))
    if texture:
        reader = UsdShade.Shader.Define(stage, path + "/UV")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex = UsdShade.Shader.Define(stage, path + "/Texture")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(os.path.relpath(texture, OUT))
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        diffuse.ConnectToSource(tex.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat

def geom(stage, path, verts, faces, uvs=None):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(verts, dtype=np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(faces, dtype=np.int32).ravel()))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    if uvs is not None:
        uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying")
        uv.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uvs.reshape(-1, 2), dtype=np.float32)))
    return mesh

def dae(stage, parent, source, collision):
    doc = collada.Collada(str(source))
    tex_files = sorted((source.parent.parent / "materials/textures").glob("*"))
    tex_files = [f for f in tex_files if f.suffix.lower() in (".jpg", ".png", ".jpeg")]
    mat = None if collision else material(stage, parent+"/Material", next(iter(tex_files),None), (0.61,0.55,0.46))
    i = 0
    for g in doc.scene.objects("geometry"):
        for p in g.primitives():
            if hasattr(p, "triangleset"):
                p = p.triangleset()
            if getattr(p, "vertex", None) is None or getattr(p, "vertex_index", None) is None:
                continue
            uv = p.texcoordset[0][p.texcoord_indexset[0]] if not collision and len(p.texcoordset) else None
            mesh = geom(stage, parent+"/Mesh"+str(i), p.vertex * (doc.assetInfo.unitmeter or 1), p.vertex_index, uv)
            if collision:
                mesh.CreateVisibilityAttr("invisible")
                UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
            else:
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
            i += 1

def house():
    stage = Usd.Stage.CreateNew(str(OUT/"house.usdc"))
    root = UsdGeom.Xform.Define(stage, "/House")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    world = ET.parse(HOUSE/"worlds/small_house.world")
    library = {}
    for m in world.findall(".//world/model"):
        name = m.get("name")
        model = m.findtext("include/uri")
        # Open the two internal sliding doorways; leave room geometry and furniture in place.
        if not model or name.startswith(("FoldingDoor","RoomCeiling","ChairA_01_005")):
            continue
        model = model.split("://")[-1]
        path = "/House/" + name
        xf = UsdGeom.Xform.Define(stage, path)
        pose = np.fromstring(m.findtext("pose","0 0 0 0 0 0"), sep=" ")
        xf.AddTranslateOp().Set(Gf.Vec3d(*pose[:3]))
        xf.AddRotateXYZOp().Set(Gf.Vec3f(*np.degrees(pose[3:])))
        if model not in library:
            libpath = path + "/Shape"
            UsdGeom.Xform.Define(stage, libpath)
            sdf = ET.parse(HOUSE/"models"/model/"model.sdf")
            for tag in ["visual","collision"]:
                for j, node in enumerate(sdf.findall(".//link/"+tag)):
                    uri = node.findtext("geometry/mesh/uri")
                    if uri:
                        dae(stage, libpath+"/"+tag+str(j), HOUSE/"models"/uri.split("://")[-1], tag=="collision")
            library[model] = libpath
        else:
            stage.DefinePrim(path+"/Shape").GetReferences().AddInternalReference(library[model])
    stage.GetRootLayer().Save()

def bottle():
    base = OUT/"006_mustard_bottle/google_16k"
    obj = trimesh.load(base/"textured.obj", force="mesh", process=False)
    verts = obj.vertices.copy()
    verts -= (verts.min(axis=0)+verts.max(axis=0))/2
    stage = Usd.Stage.CreateNew(str(OUT/"bottle.usdc"))
    root = UsdGeom.Xform.Define(stage, "/Bottle").GetPrim()
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    mesh = geom(stage,"/Bottle/Mesh",verts,obj.faces,obj.visual.uv[obj.faces])
    mat = material(stage,"/Bottle/Material",base/"texture_map.png",(0.8,0.6,0.03))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    UsdPhysics.RigidBodyAPI.Apply(root)
    UsdPhysics.MassAPI.Apply(root).CreateMassAttr(0.16)
    stage.GetRootLayer().Save()

def robot():
    tree = ET.parse(FETCH/"robots/fetch.urdf")
    for mesh in tree.findall(".//mesh"):
        mesh.set("filename", mesh.get("filename").replace("package://fetch_description", "/data/vendor/fetch/fetch_description"))
    # Passive ball casters stabilize the front and rear of the two-wheel URDF.
    for name, x in [("front",0.21),("rear",-0.21)]:
        xml = f'<robot><link name="{name}_caster"><collision><geometry><sphere radius="0.024"/></geometry></collision><inertial><mass value="0.04"/><inertia ixx="0.00001" iyy="0.00001" izz="0.00001" ixy="0" ixz="0" iyz="0"/></inertial></link><joint name="{name}_caster_joint" type="fixed"><parent link="base_link"/><child link="{name}_caster"/><origin xyz="{x} 0 0.024"/></joint></robot>'
        tree.getroot().extend(ET.fromstring(xml))
    tree.write(OUT/"fetch.urdf")

if __name__ == "__main__":
    house()
    bottle()
    robot()
