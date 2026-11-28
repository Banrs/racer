"""Trim the clamshell to the sidepod assembly seat and form the rear wheelhouse jamb."""

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from panel_work import edit
from wheel_forms import ease
from clamshell_die import Clamshell
import sidepod_press as press


def mount(bm, hand):
    U = bm.verts.layers.int["StationU"]
    V = bm.verts.layers.int["CourseV"]
    under = bm.faces.layers.int["Sidepod underwash"]
    formed_section = bm.verts.layers.int.get(
        "Rear formed section"
    ) or bm.verts.layers.int.new("Rear formed section")
    u0, u1 = 74, 100
    rows = {
        i: {v[V] - 1: v for v in bm.verts if v[U] - 1 == i and hand * v.co.y > 0}
        for i in range(u0, u1 + 1)
    }
    panel = {v for row in rows.values() for j, v in row.items() if 16 <= j <= 43}
    to_remove = {
        f for q in panel for f in q.link_faces if all(v in panel for v in f.verts)
    }
    for f in bm.faces:
        co = f.calc_center_median()
        if f[under] in (2, 3, 4) and co.y * hand > 0 and -0.886 < co.x < 1.090:
            to_remove.add(f)
    old = {v for f in to_remove for v in f.verts}
    bmesh.ops.delete(bm, geom=list(to_remove), context="FACES_ONLY")
    grid = []
    die = Clamshell()
    mirror = np.array([1, hand, 1])
    for i, row in rows.items():
        original = np.array([np.array(row[j].co) * mirror for j in range(16, 44)])
        t = original[9, 0]
        weight = ease((t + 0.889) / 0.095)
        if not weight > 0 or i == u0:
            grid.append([row[j] for j in range(16, 44)])
            continue
        s = np.clip(t, press.FORE, press.AFT)
        seat = np.asarray(press.outer_coedge(s))
        # Give the removable cassette its real 1.4 mm assembly reveal.
        tangent = np.asarray(press.seat_tangent(s))
        seat = seat - 0.0014 * tangent
        shoulder = ease((t - 0.71) / 0.20)
        if shoulder > 0:
            # The outer lip overlaps the cassette's mounting ledge on the
            # underside. Its painted extremity follows the rear fender die.
            seat[1] += shoulder * (die.rear_breadth(t) - seat[1])
            seat[2] += 0.0028 * shoulder
        root = original[0].copy()
        # Spread the mounting courses across the deck. Stacking them close
        # to the seat makes the limit surface crease as the rear arch rises.
        inner_course = 16
        while inner_course > 6 and inner_course - 1 in row:
            inner_course -= 1
        if inner_course < 16:
            start = row[inner_course].co.y * hand
            end = min(root[1], start + 0.59 * (seat[1] - start))
            redistribute = weight * ease((t + 0.25) / 0.55)
            for j in range(inner_course + 1, 17):
                phase = (j - inner_course) / (16 - inner_course)
                breadth = start + phase * (end - start)
                row[j].co.y += redistribute * (hand * breadth - row[j].co.y)
        root = np.array(row[16].co) * mirror
        tangent2 = np.array([0, tangent[1], tangent[2]])
        length = np.linalg.norm(seat - root)
        deck_direction = np.array(
            [0, 1.0, (seat[2] - root[2]) / max(0.04, seat[1] - root[1])]
        )
        deck_direction /= np.linalg.norm(deck_direction)
        A = root + 0.34 * length * deck_direction
        B = seat - 0.36 * length * tangent2
        formed = []
        for phase in np.linspace(0, 1, 16):
            f = phase
            formed.append(
                (1 - f) ** 3 * root
                + 3 * f * (1 - f) ** 2 * A
                + 3 * f * f * (1 - f) * B
                + f**3 * seat
            )
        side = press._web(s, press._blade_row((s, None, "land"))[0])
        depth = ease((s - 0.33) / 0.44)
        heel = seat + np.array([0, -0.011, -0.006])
        # A bonded return behind the roof ends at the *upper* free edge of
        # the extraction passage. The lower torpedo has its own free edge.
        heel = (1 - depth) * heel + depth * (
            np.asarray(side[press.ROOF_COURSE]) + [0, -0.010, 0.002]
        )
        inner = seat + np.array([0, -0.006, -0.0034])
        for f in (
            0.042,
            0.102,
            0.174,
            0.253,
            0.345,
            0.452,
            0.58,
            0.713,
            0.835,
            0.925,
            0.98,
            1.0,
        ):
            formed.append((1 - f) * inner + f * heel)
        formed = np.asarray(formed)
        shoulder_weight = ease((t - 0.57) / 0.18)
        if shoulder_weight:
            shoulder = die.rear_jamb(t, root, 16, heel)
            formed += shoulder_weight * (shoulder - formed)
        if t >= press.FRONT_FRAMES[-1]:
            press.mounting_return(formed, 16, t)
        # Shared vertices at the fore and aft abutments carry the wheelhouse
        # wall into its proper painted jamb. Both branches stay open between.
        points = original + weight * (formed - original)
        cells = [row[16]]
        for j, p in enumerate(points[1:], 17):
            v = row[j]
            v.co = Vector(p * mirror)
            if shoulder_weight and j >= 30:
                v[formed_section] = 1
            cells.append(v)
        grid.append(cells)
    for a, b in zip(grid, grid[1:]):
        for j in range(len(a) - 1):
            f = bm.faces.new((a[j], a[j + 1], b[j + 1], b[j]))
            f.smooth = True
            edge_course = 18 if a[0].co.x >= 0.57 else 16
            f.material_index = int(j >= edge_course)
    for q in old:
        if q.is_valid and not q.link_faces:
            bm.verts.remove(q)
    for e in list(bm.edges):
        if not e.link_faces:
            bm.edges.remove(e)


def join_shoulders(body):
    """Continue the fender grid across the forward sidepod with shared quad edges."""
    mesh = body.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    lu = bm.verts.layers.int["StationU"]
    lv = bm.verts.layers.int["CourseV"]
    for hand in (-1, 1):
        n = len(press.FRONT_FRAMES)
        frame = {
            (v[lu] - 75, v[lv] - 1): v
            for v in bm.verts
            if v.co.y * hand > 0 and 75 <= v[lu] < 75 + n and 32 <= v[lv] <= 44
        }
        deck = [frame[i, 31] for i in range(n)]
        flange = [frame[i, 43] for i in range(n)]
        returns = [
            bm.faces.get(
                (frame[i, j], frame[i + 1, j], frame[i + 1, j + 1], frame[i, j + 1])
            )
            for i in range(n - 1)
            for j in range(31, 43)
        ]
        bmesh.ops.delete(bm, geom=returns, context="FACES_ONLY")

        tool, rows = press.pressing(hand)
        active = {index for face in tool.faces for index in face}
        anchors = {rows[i][press.DECK_COURSE]: deck[i] for i in range(n)}
        vertices = {
            i: anchors[i] if i in anchors else bm.verts.new(tool.verts[i])
            for i in sorted(active)
        }
        for i, point in anchors.items():
            point.co = tool.verts[i]
        for indices, slot in zip(tool.faces, tool.material):
            face = bm.faces.new([vertices[i] for i in indices])
            face.material_index = int(slot != 0)
            face.smooth = True

        # The inboard return now meets the underside of the rolled sill. The
        # outside is one sheet all the way from the crown to the outer roll.
        pan = [vertices[rows[i][-1]] for i in range(n)]
        for i in range(n - 1):
            face = bm.faces.new((flange[i], flange[i + 1], pan[i + 1], pan[i]))
            face.material_index = 1
            face.smooth = True
    for edge in list(bm.edges):
        if not edge.link_faces:
            bm.edges.remove(edge)
    for vert in list(bm.verts):
        if not vert.link_faces:
            bm.verts.remove(vert)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def form_seats(body):
    edit(body, mount)


def install_ducts(body):
    bpy.context.view_layer.update()
    skin = BVHTree.FromObject(body, bpy.context.evaluated_depsgraph_get())
    for hand in (-1, 1):
        press.inner_duct(body.users_collection[0], body.data.materials[1], hand, skin)
