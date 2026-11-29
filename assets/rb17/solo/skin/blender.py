"""Hand tessellated skins to Blender with their exact normals."""

import bpy
import numpy as np


def mesh_object(name, mesh, materials, collection=None, smooth=True):
    """Create an object from a skin.tess.Mesh. materials maps face tag -> bpy material."""
    tags = sorted(set(mesh.tags))
    slot = {tag: i for i, tag in enumerate(tags)}
    data = bpy.data.meshes.new(name)
    data.from_pydata(mesh.P.tolist(), [], mesh.faces)
    for tag in tags:
        data.materials.append(materials[tag])
    data.polygons.foreach_set("material_index", [slot[t] for t in mesh.tags])
    data.polygons.foreach_set("use_smooth", np.ones(len(mesh.faces), bool))
    data.update()
    if mesh.normals:
        # from_pydata keeps face and corner order, so the corner normals map one to one.
        normals = np.vstack(mesh.normals)
        normals /= np.maximum(1e-12, np.linalg.norm(normals, axis=1, keepdims=True))
        data.normals_split_custom_set(normals.tolist())
    obj = bpy.data.objects.new(name, data)
    (collection or bpy.context.scene.collection).objects.link(obj)
    return obj


def cage_object(name, slab, collection=None):
    """The slab's control net as a quad mesh, for inspection and manual editing."""
    nu, nv = slab.nu, slab.nv
    faces = [
        (i * nv + j, (i + 1) * nv + j, (i + 1) * nv + j + 1, i * nv + j + 1)
        for i in range(nu - 1)
        for j in range(nv - 1)
    ]
    data = bpy.data.meshes.new(name)
    data.from_pydata(slab.control.reshape(-1, 3).tolist(), [], faces)
    data.update()
    obj = bpy.data.objects.new(name, data)
    (collection or bpy.context.scene.collection).objects.link(obj)
    obj.display_type = "WIRE"
    obj.hide_render = True
    return obj
