"""Pierce the formed wheel crowns, roof scoop and carbon exhaust deck."""

import json
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from scipy.interpolate import CubicSpline


def outline(spec, scoop, hand):
    if "perimeterXYm" in spec:
        # A single hooked opening leaves a continuous tongue in the exhaust deck.
        points = np.asarray(spec["perimeterXYm"])
        points = np.vstack((points, points[0]))
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        distance = np.r_[0, np.cumsum(lengths)]
        curve = CubicSpline(distance, points, axis=0, bc_type="periodic")
        sections = np.maximum(2, np.ceil(lengths / 0.003).astype(int))
        samples = np.concatenate(
            [
                np.linspace(start, end, count, endpoint=False)
                for start, end, count in zip(distance, distance[1:], sections)
            ]
        )
        return curve(samples) * [1, hand]
    a, b = np.asarray(spec["lipEndsXYm"])
    travel = b - a
    if scoop:
        # The inner tip hooks forward, then the outer lip runs aft along the plenum.
        controls = np.array([a, a + [-0.012, 0.22 * travel[1]], b - [0.032, 0.003], b])
    else:
        forward = np.array([-travel[1], travel[0]]) * 0.15
        controls = np.array(
            [a, a + 0.22 * travel + forward, a + 0.72 * travel + forward, b]
        )
    theta = np.arange(48) * (2 * np.pi / 48)
    t = (0.5 - 0.5 * np.cos(theta))[:, None]
    u = 1 - t
    c0, c1, c2, c3 = controls
    path = u**3 * c0 + 3 * u * u * t * c1 + 3 * u * t * t * c2 + t**3 * c3
    tangent = u * u * (c1 - c0) + 2 * u * t * (c2 - c1) + t * t * (c3 - c2)
    cross = np.column_stack((tangent[:, 1], -tangent[:, 0]))
    cross /= np.linalg.norm(cross, axis=1)[:, None]
    width = spec["mouthWidthM"] * (0.5 * np.sin(theta))[:, None]
    return (path + cross * width) * [1, hand]


def add_die(vertices, faces, slots, xy, surface, double_skin, end_slot):
    centre = np.mean(xy, axis=0)
    chord = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)
    out = np.column_stack((chord[:, 1], -chord[:, 0]))
    out /= np.linalg.norm(out, axis=1)[:, None]
    if np.sum(out * (xy - centre)) < 0:
        out *= -1
    z = []
    bottom = []
    for x, y in xy:
        p = surface.ray_cast(Vector((x, y, 2)), Vector((0, 0, -1)))[0]
        z.append(p.z)
        inner = (
            surface.ray_cast(Vector((x, y, p.z - 0.0015)), Vector((0, 0, -1)))[0]
            if double_skin
            else None
        )
        bottom.append(inner.z - 0.005 if inner is not None else p.z - 0.005)
    z = np.asarray(z)
    # The 0.8 mm tool nose forms the return. On a closed panel the
    # cutting channel continues past the inside face of the laminate.
    rings = [
        (z + 0.012, 0.0008),
        (z - 0.00006, 0.00075),
        (z - 0.00032, 0.00030),
        (z - 0.00085, 0.0),
        (np.asarray(bottom), 0.0),
    ]
    first = len(vertices)
    n = len(xy)
    for heights, expansion in rings:
        vertices.extend(np.column_stack((xy + out * expansion, heights)))
    faces.append(tuple(range(first, first + n)))
    slots.append(end_slot)
    for level in range(len(rings) - 1):
        for j in range(n):
            k = (j + 1) % n
            a = first + level * n
            faces.append((a + j, a + k, a + n + k, a + n + j))
            slots.append(0 if level < 2 else 1)
    end = first + (len(rings) - 1) * n
    faces.append(tuple(range(end, end + n)))
    slots.append(end_slot)


def open_ends(end_material):
    # The marker belongs only to the two caps of each closed cutting tool.
    # Removing generated end faces leaves a through opening on single skins.
    group = bpy.data.node_groups.new("Open laminate returns", "GeometryNodeTree")
    for direction in ("INPUT", "OUTPUT"):
        group.interface.new_socket(
            name="Geometry", in_out=direction, socket_type="NodeSocketGeometry"
        )
    inp = group.nodes.new("NodeGroupInput")
    out = group.nodes.new("NodeGroupOutput")
    select = group.nodes.new("GeometryNodeMaterialSelection")
    select.inputs["Material"].default_value = end_material
    delete = group.nodes.new("GeometryNodeDeleteGeometry")
    delete.domain = "FACE"
    delete.mode = "ALL"
    group.links.new(inp.outputs["Geometry"], delete.inputs["Geometry"])
    group.links.new(select.outputs["Selection"], delete.inputs["Selection"])
    group.links.new(delete.outputs["Geometry"], out.inputs["Geometry"])
    return group


def install(body, scoop, deck):
    data = json.loads(Path(__file__).with_name("upper-openings.json").read_text())
    tools = bpy.data.collections.new("Upper panel trimming dies")
    tools.use_fake_user = True
    end = bpy.data.materials.new("Trim tool end")
    opens = open_ends(end)
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    for obj, specs in [
        (body, data["frontCrown"] + data["rearCrown"]),
        (scoop, data["scoop"]),
        (deck, data["exhaustDeck"]),
    ]:
        stock = BVHTree.FromObject(obj, graph)
        vertices, faces, slots = [], [], []
        for hand in (-1, 1):
            for spec in specs:
                add_die(
                    vertices,
                    faces,
                    slots,
                    outline(spec, obj == scoop, hand),
                    stock,
                    obj != body,
                    2,
                )
        mesh = bpy.data.meshes.new(obj.name + " trim profiles")
        mesh.from_pydata(vertices, [], faces)
        mesh.materials.append(obj.data.materials[0])
        mesh.materials.append(obj.data.materials[min(1, len(obj.data.materials) - 1)])
        mesh.materials.append(end)
        for f, slot in zip(mesh.polygons, slots):
            f.material_index = slot
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.to_mesh(mesh)
        bm.free()
        cutter = bpy.data.objects.new(mesh.name, mesh)
        cutter.use_fake_user = True
        tools.objects.link(cutter)
        trim = obj.modifiers.new("Pierce formed laminate", "BOOLEAN")
        trim.operation, trim.solver, trim.material_mode = (
            "DIFFERENCE",
            "FLOAT" if obj == deck else "EXACT",
            "TRANSFER",
        )
        if obj == deck:
            # The enclosed deck has two close parallel skins. This tolerance
            # keeps their intersections independent at the pointed ends.
            trim.double_threshold = 1e-8
        else:
            trim.use_hole_tolerant = True
        trim.object = cutter
        obj.modifiers.new("Open ends of returns", "NODES").node_group = opens
