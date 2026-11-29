"""Form two real headlamp openings, their return walls and flush optical cassettes."""

import json
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from scipy.interpolate import CubicSpline, PchipInterpolator
from bonnet import Bonnet

HERE = Path(__file__).resolve().parent


def material(
    name, colour, metallic=0.0, roughness=0.28, transmission=0.0, emission=0.0
):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*colour, 1)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Transmission Weight"].default_value = transmission
    bsdf.inputs["IOR"].default_value = 1.51
    bsdf.inputs["Emission Color"].default_value = (*colour, 1)
    bsdf.inputs["Emission Strength"].default_value = emission
    mat.diffuse_color = (*colour, 1)
    return mat


def new_part(name, vertices, faces, materials, collection, slots=None, level=1):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(np.asarray(vertices).reshape(-1, 3).tolist(), [], faces)
    for mat in materials:
        mesh.materials.append(mat)
    if slots is not None:
        mesh.polygons.foreach_set("material_index", np.asarray(slots, np.int32))
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(mesh)
    bm.free()
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    if level:
        mod = obj.modifiers.new("Mould surface", "SUBSURF")
        mod.levels = mod.render_levels = level
    return obj


def ring_area(p):
    return np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1))


def section_data():
    data = json.loads((HERE / "lamp-die.json").read_text())
    return (
        np.array(data["outboardEdgeMetres"]),
        np.array(data["inboardEdgeMetres"]),
        data,
    )


def boundary(faces):
    edges = {
        e for f in faces for e in f.edges if sum(g in faces for g in e.link_faces) == 1
    }
    loops = []
    while edges:
        first = min(edges, key=lambda e: e.index)
        edges.remove(first)
        a, b = first.verts
        loop = [a]
        while b != loop[0]:
            loop.append(b)
            next_edges = [e for e in b.link_edges if e in edges]
            if not next_edges:
                raise ValueError("Lamp tool met an open patch boundary")
            edge = min(next_edges, key=lambda e: e.index)
            edges.remove(edge)
            b = edge.other_vert(b)
        loops.append(loop)
    return loops


def install_aperture(body, outer, inner, mould):
    mesh = body.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    seat_layer = bm.verts.layers.float.get("Optical seat") or bm.verts.layers.float.new(
        "Optical seat"
    )
    verts = np.array([v.co[:] for v in bm.verts])
    polys = [tuple(v.index for v in f.verts) for f in bm.faces]
    tree = BVHTree.FromPolygons(verts.tolist(), polys)

    # The control region beneath the optical die is removed from the real sheet.
    # The last exterior loop is shared by all neighbouring quads.
    def top(xy, z):
        p, n, f, _ = tree.ray_cast(
            Vector((float(xy[0]), float(xy[1]), float(z + 0.19))),
            Vector((0, 0, -1)),
            0.46,
        )
        if p is None:
            raise ValueError(f"Optical die leaves the nose at {xy}")
        return np.array(p), np.array(n), bm.faces[f]

    centre = (outer + inner) * 0.5
    spans = np.linalg.norm(np.diff(centre, axis=0), axis=1)
    length = np.r_[0, np.cumsum(spans)]
    grid = np.linspace(0, length[-1], 451)
    side_a = PchipInterpolator(length, outer, axis=0)(grid)
    side_b = PchipInterpolator(length, inner, axis=0)(grid)
    selected = set()
    for a, b in zip(side_a, side_b):
        width = np.linalg.norm((a - b)[:2])
        margin = min(0.014, 0.35 * width + 0.0025)
        for offset in np.linspace(-margin, width + margin, 17):
            p = a + (b - a) * (offset / width)
            selected.add(top(p[:2], p[2])[2])
    for q in (centre[0], centre[-1]):
        for angle in np.linspace(0, 2 * np.pi, 20, endpoint=False):
            p = q[:2] + 0.008 * np.array([np.cos(angle), np.sin(angle)])
            selected.add(top(p, q[2])[2])
    rings = boundary(selected)
    if len(rings) > 1:
        # Complete any isolated parent cells wholly surrounded by the optical tool.
        for loop in sorted(rings, key=len)[:-1]:
            vv = set(loop)
            selected.update(
                f for v in loop for f in v.link_faces if all(a in vv for a in f.verts)
            )
        rings = boundary(selected)
    if len(rings) != 1:
        raise ValueError(
            f"Optical die crosses {len(rings)} disjoint regions on the clamshell"
        )
    loop = rings[0]
    old = np.array([v.co[:] for v in loop])
    contour = np.vstack((outer, inner[::-1]))
    if ring_area(old) * ring_area(contour) < 0:
        contour = contour[::-1]
    ds = np.r_[
        0, np.cumsum(np.linalg.norm(np.roll(contour, -1, axis=0) - contour, axis=1))
    ]
    spline = CubicSpline(
        ds / ds[-1], np.vstack((contour, contour[0])), axis=0, bc_type="periodic"
    )
    dense = spline(np.arange(6000) / 6000)
    # Establish the two branches from the chart's actual longitudinal ends.
    # Each bank is matched independently by axial position, so an exterior
    # control cannot jump across the narrow strip at the elbow.
    chart = np.column_stack(mould.develop(old[:, :2]))
    ii = int(np.argmin(chart[:, 0]))
    loop = loop[ii:] + loop[:ii]
    old = np.array([v.co[:] for v in loop])
    chart = np.column_stack(mould.develop(old[:, :2]))
    split = int(np.argmax(chart[:, 0]))
    if not 0 < split < len(loop) - 1:
        raise ValueError("Invalid routing at an optical end")
    spos, dpos = mould.develop(dense[:, :2])
    s0, s1 = mould.ends
    if np.mean(chart[1:split, 1]) < np.mean(chart[split + 1 :, 1]):
        loop = [loop[0], *loop[:0:-1]]
        old = np.array([v.co[:] for v in loop])
        chart = np.column_stack(mould.develop(old[:, :2]))
        split = int(np.argmax(chart[:, 0]))
    # Put the beginning of the inner rail on the nose cap and follow its
    # outboard side forward in chart order, including the rounded tip faces.
    cap = np.array([np.argmin(spos), np.argmax(spos)])
    seq = np.roll(np.arange(len(dense)), -cap[0])
    mid = int(np.flatnonzero(seq == cap[1])[0])
    if np.mean(dpos[seq[1:mid]]) < np.mean(dpos[seq[mid + 1 :]]):
        seq = np.r_[seq[0], seq[:0:-1]]
        mid = int(np.flatnonzero(seq == cap[1])[0])
    seq = np.r_[seq, seq[0]]

    def route(parent, ix, start, stop):
        raw = parent[:, 0]
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(parent, axis=0), axis=1))]
        frac = arc / max(1.0e-8, arc[-1])
        forward = raw[-1] > raw[0]
        v = raw if forward else -raw
        ordered = np.maximum.accumulate(v)
        q = (ordered - ordered[0]) / max(1.0e-8, ordered[-1] - ordered[0])
        q = 0.965 * q + 0.035 * frac
        ss = spos[ix] if forward else -spos[ix]
        ordered = np.maximum.accumulate(ss)
        physical = ordered[0] + q * (ordered[-1] - ordered[0])
        return np.interp(physical, ordered, np.linspace(start, stop, len(ix)))

    past = np.vstack((chart[split:], chart[0]))
    t = np.r_[
        route(chart[: split + 1], seq[: mid + 1], 0, mid / len(dense))[:-1],
        route(past, seq[mid:], mid / len(dense), 1),
    ]
    # Parameter orientation of this specific die in the smooth periodic spline.
    die_start = seq[0] / len(dense)
    die_sign = 1 if seq[1] == (seq[0] + 1) % len(dense) else -1
    # Retain manufacturing dimensions around the whole opening. Three inner
    # spans per outer span leave short, even curves under the lens.
    fine = np.ravel(
        np.column_stack([t[:-1] + f * np.diff(t) for f in (0, 1 / 3, 2 / 3)])
    )
    fine = (die_start + die_sign * fine) % 1.0
    inner_curve = spline(fine)
    old_fine = np.vstack(
        [
            (1 - f) * old[j] + f * old[(j + 1) % len(old)]
            for j in range(len(old))
            for f in (0, 1 / 3, 2 / 3)
        ]
    )
    tipz = np.array([top(q[:2], q[2])[0][2] for q in inner_curve])
    nodes = list(bm.verts)
    cache = {v.index for f in selected for v in f.verts if v not in set(loop)}
    bmesh.ops.delete(bm, geom=list(selected), context="FACES_ONLY")
    for i in sorted(cache):
        v = nodes[i]
        if v.is_valid and not v.link_faces:
            bm.verts.remove(v)

    def add(vs, material=0):
        face = bm.faces.new(vs)
        face.material_index = material
        face.smooth = True

    for edge in list(bm.edges):
        if not edge.link_faces:
            bm.edges.remove(edge)

    def sheet(f, points, parent, localz):
        a, b = mould.develop(parent[:, :2])
        c, d = mould.develop(points[:, :2])
        xy = mould.xy((1 - f) * a + f * c, (1 - f) * b + f * d)
        xy[:, 1] *= np.sign(points[:, 1])
        # All the surrounding paint and both sides of the flush socket belong
        # to one mould. Coordinates are routed in its curving section chart.
        heights = mould.height(xy)
        discrepancy = parent[:, 2] - mould.height(parent[:, :2])
        heights += discrepancy * (1 - f) ** 2 * (1 + 2 * f)
        return [bm.verts.new(p.tolist()) for p in np.c_[xy, heights]]

    coarse = sheet(0.28, inner_curve[::3], old, tipz[::3])
    dense_row = sheet(0.61, inner_curve, old_fine, tipz)
    for j in range(len(loop)):
        k = (j + 1) % len(loop)
        add([loop[j], loop[k], coarse[k], coarse[j]])
        a, b, c, d = (dense_row[(3 * j + h) % len(dense_row)] for h in range(4))
        if j % 2:
            add([coarse[j], coarse[k], d, c])
            add([coarse[j], c, b, a])
        else:
            add([coarse[j], coarse[k], b, a])
            add([coarse[k], d, c, b])
    mid = sheet(0.88, inner_curve, old_fine, tipz)
    lip = [bm.verts.new(q.tolist()) for q in inner_curve]
    for vertex in dense_row:
        vertex[seat_layer] = 0.16
    for vertex in mid:
        vertex[seat_layer] = 0.68
    for vertex in lip:
        vertex[seat_layer] = 1.0
    # A rolled paint edge and a downturned inner bearing. The roof of the lens
    # cavity is empty. The separate cassette sits behind this opening.
    prev = dense_row
    for row in (mid, lip):
        for j, v in enumerate(prev):
            k = (j + 1) % len(prev)
            add([v, prev[k], row[k], row[j]])
        prev = row
    local_t = spline(fine % 1, 1)
    out = np.c_[local_t[:, 1], -local_t[:, 0]]
    if ring_area(inner_curve) < 0:
        out *= -1
    out /= np.linalg.norm(out, axis=1)[:, None]
    for shrink, drop, slot in (
        (0.00032, 0.00040, 0),
        (0.00062, 0.0012, 1),
        (0.00055, 0.0048, 1),
    ):
        q = inner_curve.copy()
        q[:, :2] -= shrink * out
        q[:, 2] -= drop
        row = [bm.verts.new(pt.tolist()) for pt in q]
        for vertex in row:
            vertex[seat_layer] = 1.0
        for j, v in enumerate(prev):
            k = (j + 1) % len(prev)
            add([v, prev[k], row[k], row[j]], slot)
        prev = row
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def panels(a, b, width=0.9, inset=0.0, shape=0.0):
    c = (a + b) * 0.5
    # Close the actual rounded end of the strip as a finite section. No fan
    # of overlapping triangles or duplicated pole vertices.
    u = np.array([-0.5, -0.42, -0.20, 0, 0.2, 0.42, 0.5])
    p = c[:, None, :] + width * u[None, :, None] * (a - b)[:, None, :]
    p[:, :, 2] += inset + shape * (1.0 - (2 * u) ** 2)
    return p


def solid_strip(top, bottom):
    n, w = top.shape[:2]
    v = np.concatenate((top.reshape(-1, 3), bottom.reshape(-1, 3)))
    ff = []
    slots = []

    def idx(i, j, k):
        return k * n * w + i * w + j

    for k in (0, 1):
        for i in range(n - 1):
            for j in range(w - 1):
                ff.append(
                    (
                        idx(i, j, k),
                        idx(i, j + 1, k),
                        idx(i + 1, j + 1, k),
                        idx(i + 1, j, k),
                    )
                )
                slots.append(k)
    edge = (
        [(i, 0) for i in range(n)]
        + [(n - 1, j) for j in range(1, w)]
        + [(i, w - 1) for i in range(n - 2, -1, -1)]
        + [(0, j) for j in range(w - 2, 0, -1)]
    )
    for (i, j), (next_i, next_j) in zip(edge, edge[1:] + edge[:1]):
        ff.append((
            idx(i, j, 0), idx(next_i, next_j, 0),
            idx(next_i, next_j, 1), idx(i, j, 1),
        ))
        slots.append(1)
    return v, ff, slots


def build(body):
    outer, inner, data = section_data()
    mould = Bonnet(body, outer, inner)
    mould.form(body)
    for rail in (outer, inner):
        rail[:, 2] = mould.height(rail[:, :2])
    glass = material(
        "Clear hard-coated lamp cover", (0.88, 0.94, 0.985), 0, 0.062, 0.98
    )
    socket = material("Headlamp black moulding", (0.012, 0.017, 0.023), 0.18, 0.27)
    bowl = material("Vacuum-metallised optical housing", (0.26, 0.33, 0.43), 0.83, 0.23)
    guide = material("Front light guide", (0.65, 0.78, 0.94), 0.32, 0.17, 0.60, 0.13)
    reflector = material("Projector reflectors", (0.70, 0.79, 0.87), 0.89, 0.17)
    light = material("Projector exit faces", (0.89, 0.96, 1.0), 0.08, 0.10, 0.14, 1.2)
    for sign, label in ((-1.0, "L"), (1.0, "R")):
        a = outer * [1, sign, 1]
        b = inner * [1, sign, 1]
        install_aperture(body, a, b, mould)
        c = (a + b) * 0.5
        cover = panels(a, b, 0.937, -data["coverSetbackMM"] * 0.001, 0.00018)
        v, f, _ = solid_strip(cover, cover - [0, 0, data["windowGaugeMM"] * 0.001])
        new_part(
            label + " | flush formed headlamp cover",
            v,
            f,
            [glass],
            body.users_collection[0],
        )
        depth = 0.005 + 0.011 * np.clip((abs(c[:, 1]) - 0.75) / 0.12, 0, 1)
        tray = panels(a, b, 0.956)
        for j, q in enumerate(np.linspace(-1, 1, tray.shape[1])):
            tray[:, j, 2] -= 0.002 + (1.0 - abs(q) ** 6) * depth
        v, f, skin = solid_strip(tray, tray - [0, 0, 0.0013])
        for idx in range((len(tray) - 1) * (tray.shape[1] - 1)):
            j = idx % (tray.shape[1] - 1)
            skin[idx] = 1 if 0 < j < tray.shape[1] - 2 else 0
        new_part(
            label + " | recessed optical cassette",
            v,
            f,
            [socket, bowl],
            body.users_collection[0],
            skin,
        )
        where = (np.abs(c[:, 1]) > 0.215) & (np.abs(c[:, 1]) < 0.84)
        k = np.flatnonzero(where)
        # The guide fades into the curved light pipe along its actual centreline.
        # Its end is a rounded taper under the six separate reflectors.
        distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(c[k], axis=0), axis=1))]
        fade = np.clip((distance[-1] - distance) / 0.064, 0, 1)
        fade = fade * fade * (3.0 - 2.0 * fade)
        half = (0.018 + 0.105 * fade)[:, None]
        ca = 0.53 * a[k] + 0.47 * b[k]
        stripe = panels(
            ca - half * (a[k] - b[k]), ca + half * (a[k] - b[k]), 1.0, -0.00265, 0.00026
        )
        v, f, _ = solid_strip(stripe, stripe - [0, 0, 0.0013])
        new_part(
            label + " | bonnet light guide", v, f, [guide], body.users_collection[0]
        )
        vertices = []
        faces = []
        slots = []
        for center in np.asarray(data["projectorCentresMetres"]) * [1, sign, 1]:
            # Each six-sided optical bank faces forward under a single flush cover.
            closest = np.argmin(np.linalg.norm(c[:, :2] - center[:2], axis=1))
            du = c[min(closest + 1, len(c) - 1)] - c[max(0, closest - 1)]
            du /= np.linalg.norm(du)
            dv = a[closest] - b[closest]
            dv -= du * (dv @ du)
            dv /= np.linalg.norm(dv)
            normal = np.cross(du, dv)
            normal *= np.sign(normal[2])
            normal /= np.linalg.norm(normal)
            s = (
                (center[:2] - b[closest, :2])
                @ (a[closest, :2] - b[closest, :2])
                / max(1e-9, np.sum((a[closest, :2] - b[closest, :2]) ** 2))
            )
            middle = b[closest] + np.clip(s, 0.19, 0.81) * (a[closest] - b[closest])
            middle[:2] = center[:2]
            middle[2] = mould.height(center[:2])[0]
            middle -= normal * 0.0051
            # The lamps look along the car. The outer cover follows the bonnet,
            # while the six individual projectors have forward-facing exit pupils.
            # Both local axes are physical mounting axes of the optical bench.
            face_normal = np.array([-0.93, 0.035 * sign, 0.366])
            face_normal /= np.linalg.norm(face_normal)
            right = np.array([0, sign, 0.0])
            right -= face_normal * (right @ face_normal)
            right /= np.linalg.norm(right)
            up = np.cross(face_normal, right)
            up *= np.sign(up[2])
            base = len(vertices)
            optics = []
            for j, (h, size) in enumerate(
                (
                    (-0.011, 0.78),
                    (-0.006, 1.04),
                    (-0.001, 1.0),
                    (0.0002, 0.92),
                    (0.0010, 0.82),
                )
            ):
                for phi in np.arange(24) * 2 * np.pi / 24:
                    x = np.sign(np.cos(phi)) * abs(np.cos(phi)) ** 0.47
                    y = np.sign(np.sin(phi)) * abs(np.sin(phi)) ** 0.47
                    optics.append(
                        middle
                        + size * (0.0124 * x * right + 0.0110 * y * up)
                        + h * face_normal
                    )
                if j:
                    for k in range(24):
                        i = (k + 1) % 24
                        faces.append(
                            (
                                base + (j - 1) * 24 + k,
                                base + (j - 1) * 24 + i,
                                base + j * 24 + i,
                                base + j * 24 + k,
                            )
                        )
                        slots.append(0)
            optics = np.asarray(optics)
            optics[:, 2] -= max(
                0.0, np.max(optics[:, 2] - mould.height(optics[:, :2])) + 0.00185
            )
            vertices.extend(optics)
            # The planar optical exit and backing are genuine caps.
            faces.append(tuple(base + 4 * 24 + k for k in range(24)))
            slots.append(1)
            faces.append(tuple(base + k for k in range(24)))
            slots.append(0)
        new_part(
            label + " | six projector optics",
            vertices,
            faces,
            [reflector, light],
            body.users_collection[0],
            slots,
            0,
        )
    return outer
