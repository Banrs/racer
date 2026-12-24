# The Blender half of tools/import_car.py and tools/import_gt3.py (which run it): reads an FBX or glTF scene and dumps
# its triangles, untouched.
#
#   blender -b --factory-startup --python tools/import_fbx.py -- <car.fbx | car.glb> <out.npz>
#
# out.npz: P, N, UV   one row per triangle corner (3 per triangle), world space as Blender imported it (+Z up)
#          obj, mat   one index per triangle into the lists in meta
#          meta       JSON: { objects: [{ name, chain: [name, parent, grandparent, ...] }], materials: [name],
#                             nodes: { name: world matrix (4 rows) } for every node of the scene, empties included }
import bpy, sys, json
import numpy as np

src, out = sys.argv[sys.argv.index("--") + 1:][:2]
bpy.ops.wm.read_factory_settings(use_empty=True)
if src.lower().endswith((".glb", ".gltf")):
    bpy.ops.import_scene.gltf(filepath=src)
else:
    try:
        bpy.ops.wm.fbx_import(filepath=src)
    except Exception:
        bpy.ops.import_scene.fbx(filepath=src)

materials = []; objects = []; P = []; N = []; UV = []; OBJ = []; MAT = []
def material(name):
    if name not in materials: materials.append(name)
    return materials.index(name)

for o in bpy.context.scene.objects:
    if o.type != "MESH": continue
    me = o.data; me.calc_loop_triangles(); nt = len(me.loop_triangles)
    if not nt: continue
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    lv = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", lv)
    ln = np.empty(len(me.loops) * 3, np.float32)
    try: me.corner_normals.foreach_get("vector", ln)
    except Exception: me.loops.foreach_get("normal", ln)
    ln = ln.reshape(-1, 3)
    uv = np.zeros(len(me.loops) * 2, np.float32)
    if me.uv_layers: me.uv_layers[0].data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)
    tl = np.empty(nt * 3, np.int32); me.loop_triangles.foreach_get("loops", tl)
    tm = np.empty(nt, np.int32); me.loop_triangles.foreach_get("material_index", tm)
    M = np.array(o.matrix_world, np.float64); R = M[:3, :3]
    if np.linalg.det(R) < 0: tl = tl.reshape(-1, 3)[:, ::-1].reshape(-1)          # a mirrored object: keep the winding
    slots = [material(m.name if m else "none") for m in me.materials] or [material("none")]
    chain = []; n = o
    while n: chain.append(n.name); n = n.parent
    P.append((co[lv[tl]].astype(np.float64) @ R.T + M[:3, 3]).astype(np.float32))
    N.append((ln[tl].astype(np.float64) @ np.linalg.inv(R)).astype(np.float32))
    UV.append(uv[tl]); OBJ.append(np.full(nt, len(objects), np.int32)); MAT.append(np.array(slots, np.int32)[np.minimum(tm, len(slots) - 1)])
    objects.append({"name": o.name, "chain": chain})

np.savez(out, P=np.concatenate(P), N=np.concatenate(N), UV=np.concatenate(UV), obj=np.concatenate(OBJ), mat=np.concatenate(MAT),
         meta=json.dumps({"objects": objects, "materials": materials,
                          "nodes": {o.name: [list(row) for row in o.matrix_world] for o in bpy.context.scene.objects}}))
print("RES dumped", sum(len(a) for a in OBJ), "triangles from", len(objects), "meshes")
