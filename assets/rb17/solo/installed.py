"""Install the separately editable mechanical, optical and cockpit assemblies."""

from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

HERE = Path(__file__).resolve().parent


def world_points(obj):
    local = np.asarray([v.co[:] for v in obj.data.vertices])
    transform = np.asarray(obj.matrix_world)
    return local @ transform[:3, :3].T + transform[:3, 3]


def shift_world(obj, delta):
    transform = obj.matrix_world.copy()
    transform.translation += Vector(delta)
    obj.matrix_world = transform


def fit_firewall(obj, shell, graph):
    """Seat the upholstered bulkhead underneath the closed cabin envelope."""
    covers = [shell]
    for name in (
        "Carbon roof hoop and engine coaming",
        "L | gullwing outer shell",
        "R | gullwing outer shell",
    ):
        covers.append(BVHTree.FromObject(bpy.data.objects[name], graph))
    points = world_points(obj.evaluated_get(graph))
    base = points[:, 2].min()
    scale = 1.0
    for x, y, z in points[points[:, 2] > 0.65]:
        hits = [
            cover.ray_cast(Vector((x, y, 1.4)), Vector((0, 0, -1)))[0]
            for cover in covers
        ]
        roof = max((p.z for p in hits if p is not None), default=0.0)
        if roof > 0.65:
            # Allow for the 5.2 mm structural roof and the upholstery clearance.
            scale = min(scale, (roof - 0.009 - base) / (z - base))
    points = world_points(obj)
    points[:, 2] = base + (points[:, 2] - base) * scale
    inverse = np.linalg.inv(np.asarray(obj.matrix_world))
    local = points @ inverse[:3, :3].T + inverse[:3, 3]
    obj.data.vertices.foreach_set("co", np.asarray(local, dtype="f4").ravel())
    obj.data.update()


def install(body):
    library = HERE / "package" / "installed-components.blend"
    with bpy.data.libraries.load(str(library), link=False) as (source, target):
        target.objects = sorted(source.objects)
    objects = [o for o in target.objects if o and o.type == "MESH"]
    collection = bpy.data.collections.new("Cockpit and installed equipment")
    bpy.context.scene.collection.children.link(collection)
    for obj in objects:
        collection.objects.link(obj)
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    shell = BVHTree.FromObject(body, graph)
    for obj in objects:
        if obj.name.startswith("Mirror •"):
            p = world_points(obj)
            foot = p[p[:, 2] <= p[:, 2].min() + 0.0025].mean(axis=0)
            hit, _, _, _ = shell.ray_cast(
                Vector((*foot[:2], foot[2] + 0.12)), Vector((0, 0, -1)), 0.29
            )
            if hit is not None:
                shift_world(obj, (0, 0, hit.z - foot[2] - 0.002))
        elif obj.name == "Monocoque • upholstered engine firewall":
            fit_firewall(obj, shell, graph)
        elif "friction ring" in obj.name or obj.name.startswith("Brake bell"):
            # Already machined with circumferential stations. Keep the sharp
            # friction faces, ventilation channels and pilot bores in their cages.
            for modifier in list(obj.modifiers):
                if modifier.type == "SUBSURF":
                    obj.modifiers.remove(modifier)
    return objects


def wheel_carriers():
    def parent_preserving_pose(obj, parent):
        transform = obj.matrix_world.copy()
        obj.parent = parent
        obj.matrix_world = transform

    for axle in ("Front", "Rear"):
        for side in ("Left", "Right"):
            corner = axle + " " + side
            spindle = bpy.data.objects[corner + " spindle"]
            carrier = bpy.data.objects.new(corner + " upright pivot", None)
            spindle.users_collection[0].objects.link(carrier)
            carrier.empty_display_type = "PLAIN_AXES"
            carrier.empty_display_size = 0.085
            carrier.matrix_world = spindle.matrix_world.copy()
            bpy.context.view_layer.update()
            parent_preserving_pose(spindle, carrier)
            for obj in bpy.context.scene.objects:
                if obj.type != "MESH":
                    continue
                if obj.name.endswith(" · " + corner):
                    if obj.name.startswith(
                        (
                            "Outboard carbon friction ring",
                            "Inboard carbon friction ring",
                            "Brake bell",
                        )
                    ):
                        parent_preserving_pose(obj, spindle)
                    elif obj.name.startswith("Carbon brake caliper"):
                        parent_preserving_pose(obj, carrier)
                elif obj.name == axle + " bearing upright · " + side:
                    parent_preserving_pose(obj, carrier)


def seat_wiper():
    from mathutils import Matrix

    graph = bpy.context.evaluated_depsgraph_get()
    glass = [
        BVHTree.FromObject(bpy.data.objects[name], graph)
        for name in ("Laminated windscreen", "Carbon roof hoop and engine coaming")
    ]

    def height(x, y):
        hits = [
            tree.ray_cast(Vector((x, y, 1.45)), Vector((0, 0, -1)), 1.25)[0]
            for tree in glass
        ]
        return max(p.z for p in hits if p is not None)

    blade = bpy.data.objects["Wiper • articulated rubber blade"]
    p = world_points(blade)
    rings = p.reshape(-1, 6, 3)
    shifts = []
    for ring in rings:
        dz = max(height(x, y) - z for x, y, z in ring) + 0.00025
        ring[:, 2] += dz
        shifts.append(dz)
    inverse = np.linalg.inv(np.asarray(blade.matrix_world))
    local = p @ inverse[:3, :3].T + inverse[:3, 3]
    blade.data.vertices.foreach_set("co", np.asarray(local, dtype="f4").ravel())
    blade.data.update()
    foot = bpy.data.objects["Wiper • escutcheon"]
    root = world_points(foot)
    seat = np.median([height(x, y) - z for x, y, z in root]) - 0.0007
    pivot = np.asarray([-1.669, 0.0, height(-1.669, 0.0)])
    # The rigid arm pivots about its bushing. Only the compliant rubber blade
    # is formed to the compound windscreen.
    arm = bpy.data.objects["Wiper • tapered carbon arm"]
    p = world_points(arm)
    tip = p[np.argmax(p[:, 0])]
    offset = np.interp(tip[0], rings[:, :, 0].mean(axis=1), shifts)
    slope = np.arctan2(seat - offset, tip[0] - pivot[0])
    hinge = (
        Matrix.Translation(Vector(pivot))
        @ Matrix.Rotation(slope, 4, "Y")
        @ Matrix.Translation(Vector(-pivot))
    )
    for o in bpy.context.scene.objects:
        if o.name.startswith("Wiper •") and o != blade:
            shift_world(o, (0, 0, seat))
            if o.name in ("Wiper • tapered carbon arm", "Wiper • tension link"):
                o.matrix_world = hinge @ o.matrix_world
