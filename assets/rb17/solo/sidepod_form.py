"""Trim the clamshell to the sidepod assembly seat and form the rear wheelhouse jamb."""

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from scipy.interpolate import CubicSpline
from panel_work import edit
from wheel_forms import ease
from clamshell_die import Clamshell
import sidepod_press as press


def mount(bm, hand):
    U = bm.verts.layers.int["StationU"]
    V = bm.verts.layers.int["CourseV"]
    under = bm.faces.layers.int["Sidepod underwash"]
    cassette = bm.faces.layers.int.get(
        "Removable cassette stock"
    ) or bm.faces.layers.int.new("Removable cassette stock")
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
        root = original[0].copy()
        # Spread the mounting courses across the deck. Stacking them close
        # to the seat makes the limit surface crease as the rear arch rises.
        inner_course = 16
        while inner_course > 6 and inner_course - 1 in row:
            inner_course -= 1
        if inner_course < 16:
            start = row[inner_course].co.y * hand
            end = min(root[1], start + 0.59 * (seat[1] - start))
            # Leave room inboard of the painted contour for regular deck
            # courses as the clamshell widens over the wheel.
            crest_y = press.housing_contour(s)[1]
            end = min(end, start + 0.62 * (crest_y - start))
            redistribute = weight * ease((t + 0.52) / 0.34)
            for j in range(inner_course + 1, 17):
                phase = (j - inner_course) / (16 - inner_course)
                breadth = start + phase * (end - start)
                row[j].co.y += redistribute * (hand * breadth - row[j].co.y)
        root = np.array(row[16].co) * mirror
        if t >= press.FRONT_FRAMES[-1]:
            if t > 0.20:
                root[2] += ease((t - 0.20) / 0.18) * (
                    die.height(root[0], root[1]) - root[2]
                )
            formed = die.housing_dock(t, root, 16)
        else:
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
            heel = seat + np.array([0, -0.011, -0.006])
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
        # Shared vertices at the fore and aft abutments carry the wheelhouse
        # wall into its proper painted jamb. Both branches stay open between.
        points = original + weight * (formed - original)
        cells = [row[16]]
        for j, p in enumerate(points[1:], 17):
            v = row[j]
            v.co = Vector(p * mirror)
            if t >= press.FRONT_FRAMES[-1]:
                v[formed_section] = 1
            cells.append(v)
        grid.append(cells)
    for a, b in zip(grid, grid[1:]):
        for j in range(len(a) - 1):
            f = bm.faces.new((a[j], a[j + 1], b[j + 1], b[j]))
            f.smooth = True
            edge_course = 18 if a[0].co.x >= 0.57 else 16
            f.material_index = int(j >= edge_course)
            if (
                j + 16 >= 25
                and a[0].co.x >= press.FRONT_FRAMES[-1] - 0.0001
                and b[0].co.x <= press.AFT + 0.0001
            ):
                f[cassette] = 1
    for q in old:
        if q.is_valid and not q.link_faces:
            bm.verts.remove(q)
    for e in list(bm.edges):
        if not e.link_faces:
            bm.edges.remove(e)


def shoulder_edge(bm, boundary, frame_x, spans):
    """Carry the sidepod's longitudinal courses into the clamshell as quads."""
    inset = []
    removed = set()
    guides = [{} for _ in range(4)]
    for i, (a, b) in enumerate(zip(boundary, boundary[1:])):
        strip = []
        for ring in guides:
            edge = bm.edges.get((a, b))
            adjacent = [f for f in edge.link_faces if f not in removed] if edge else []
            if len(adjacent) != 1 or len(adjacent[0].verts) != 4:
                break
            face = adjacent[0]
            verts = list(face.verts)
            k = verts.index(a)
            step = 1 if verts[(k + 1) % 4] == b else -1
            c, d = verts[(k - step) % 4], verts[(k + 2 * step) % 4]
            ring[i], ring[i + 1] = np.array(c.co), np.array(d.co)
            strip.append((c, d, face.material_index))
            removed.add(face)
            a, b = c, d
        if not strip:
            raise ValueError("Missing painted clamshell quad at the housing contour")
        inset.append(strip)
    bmesh.ops.delete(bm, geom=list(removed), context="FACES_ONLY")
    curves = [
        CubicSpline(
            frame_x[sorted(ring)],
            [ring[i] for i in sorted(ring)],
            axis=0,
            bc_type="natural",
        )
        if len(ring) >= 2
        else None
        for ring in guides
    ]

    def quad(ring, material):
        face = bm.faces.new(ring)
        face.smooth = True
        face.material_index = material

    crest = []
    for i, (a, b, count, strip) in enumerate(zip(boundary, boundary[1:], spans, inset)):
        fractions = np.linspace(0, 1, count + 1)
        x = frame_x[i] + (frame_x[i + 1] - frame_x[i]) * fractions
        outside = (
            [a] + [bm.verts.new(a.co.lerp(b.co, f)) for f in fractions[1:-1]] + [b]
        )
        crest.extend(outside[:-1])
        for depth, (c, d, material) in enumerate(strip):
            if depth == len(strip) - 1:
                # Odd edge counts reduce in pairs well inboard of the crest.
                quad((c, d, outside[-1], outside[-2]), material)
                for j in range(count - 2, 0, -2):
                    quad((c, outside[j + 1], outside[j], outside[j - 1]), material)
                break
            inside = [c]
            for f, u in zip(fractions[1:-1], x[1:-1]):
                position = curves[depth](u)
                v = bm.verts.new(position)
                v.copy_from_vert_interp((c, d), f)
                v.co = position
                inside.append(v)
            inside.append(d)
            for k in range(count):
                quad((outside[k], outside[k + 1], inside[k + 1], inside[k]), material)
            outside = inside
    return crest + [boundary[-1]]


def fair_forward_deck(bm, hand, tool, rows, vertices, flange, deck):
    """Carry a common section from the window sill through the louvre lands."""
    station = bm.verts.layers.int["StationU"]
    course = bm.verts.layers.int["CourseV"]
    sill = {
        (v[station], v[course]): np.array(v.co) * [1, hand, 1]
        for v in bm.verts
        if 79 <= v[station] <= 87 and 3 <= v[course] <= 7 and v.co.y * hand > 0
    }
    sections = []
    for i in range(79, 88):
        points = np.array([sill[i, j] for j in range(3, 8)])
        x, y, z = points[2]
        # Recover the tangent of the existing inner sill on its uneven courses.
        slope = np.polynomial.polynomial.polyfit(points[:, 1] - y, points[:, 2], 2)[1]
        sections.append((x, y, z, slope))
    sections = np.asarray(sections)
    rail = CubicSpline(sections[:, 0], sections[:, 1:], bc_type="natural", axis=0)

    inner = {
        v for v in bm.verts
        if v.co.y * hand > 0 and 5 <= v[course] <= 32
    }
    inner.update(vertices[k] for band in tool.band.values() for k in band)
    # Between the upper stock and the first gill the cassette contains closely
    # spaced wall courses. At the forward end these lie on the same outer sheet.
    web = {vertices[k] for row in rows for k in row[:press.DECK_COURSE] if k in vertices}
    inner.update(web)
    # The pressed lips, open throats and their folded returns keep their signed
    # offset from the unpierced deck through the forming operation.
    lower = set(vertices.values()) - inner
    original = [v.co.z for v in deck]
    for v in inner | lower:
        x, signed_y, z = v.co
        if not sections[0, 0] < x < 0.16:
            continue
        y = hand * signed_y
        start, height, tangent = rail(x)
        seat, _, width, *_ = press._lower(x)
        end = seat + 0.62 * (width - seat)
        if not start < y < end:
            continue
        outer_z = press._deck_z(x, end)
        h = 0.00025
        outer_slope = (press._deck_z(x, end + h) - press._deck_z(x, end - h)) / (2 * h)
        span = end - start
        t = (y - start) / span
        a = span * tangent
        b = span * outer_slope
        dz = outer_z - height
        fair = height + t * (a + t * (3 * dz - 2 * a - b + t * (a + b - 2 * dz)))
        stock = press._deck_z(x, y) if v in lower else z
        if stock - z > 0.040:
            continue
        longitudinal = ease((x + 0.61) / 0.23) * (1 - ease((x - 0.015) / 0.145))
        v.co.z += longitudinal * (fair - stock)
    # The bonded flange sits directly below this edge. Carry its gauge through
    # the displacement or its carbon underside can pierce the lowered paint.
    for backing, edge, before in zip(flange, deck, original):
        backing.co.z += edge.co.z - before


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

        # The outer blank is replaced by the continuation of the same
        # painted sheet, from the rising shoulder into the extractor wall.
        layer = bm.faces.layers.int["Removable cassette stock"]
        cut = {f for f in bm.faces if f[layer] and f.calc_center_median().y * hand > 0}
        crest_edges = {
            e
            for f in cut
            for e in f.edges
            if all(v[lv] == 26 for v in e.verts)
            and any(other not in cut for other in e.link_faces)
        }
        crest_verts = {v for e in crest_edges for v in e.verts}
        # The full upper panel is severed on a common transverse frame at
        # each end. The band uses those same vertices through its breadth.
        ends = {}
        for x in (press.FRONT_FRAMES[-1], press.AFT):
            ends[x] = {
                j: min(
                    (v for v in bm.verts if v[lv] == j + 1 and hand * v.co.y > 0),
                    key=lambda v: abs(v.co.x - x),
                )
                for j in range(25, 44 if x == press.AFT else 32)
            }
        bmesh.ops.delete(bm, geom=list(cut), context="FACES_ONLY")
        boundary = sorted(crest_verts, key=lambda v: v.co.x)
        frame_x = np.array([v.co.x for v in boundary])
        spans = press.SHOULDER_SPANS
        if len(spans) + 1 != len(frame_x):
            raise ValueError("Unexpected number of clamshell frames at the shoulder")
        fine_x = np.r_[
            np.concatenate(
                [
                    np.linspace(a, b, n, endpoint=False)
                    for a, b, n in zip(frame_x, frame_x[1:], spans)
                ]
            ),
            frame_x[-1],
        ]
        crest = shoulder_edge(bm, boundary, frame_x, spans)
        tool, rows = press.pressing(hand, fine_x)
        active = {index for face in tool.faces for index in face}
        anchors = {rows[i][press.DECK_COURSE]: deck[i] for i in range(n)}
        for vertex, cells in zip(crest, tool.band.values(), strict=True):
            anchors[cells[0]] = vertex
        for x, section in ends.items():
            for j, index in enumerate(tool.band[x], 25):
                anchors[index] = section[j]
        for j, index in enumerate(rows[-1][: press.ROOF_COURSE + 1], 31):
            point = ends[press.AFT][j]
            if abs(point.co.x - press.AFT) < 0.003:
                anchors[index] = point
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

        fair_forward_deck(bm, hand, tool, rows, vertices, flange, deck)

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


CREST_COURSE = 26  # the cage row that lies on the crest of the painted shoulder
CREST_CREASE = 0.7  # subdivision crease along it: a tight edge, not a knife
CREST_SPAN = (0.10, 0.30, 1.13)  # the crease fades in from the door and runs to the crown slot


def crest_edge(body):
    """Keep the crest of the painted shoulder crisp from the door to the crown slot.

    The cage carries a single row of vertices on the crest, with its neighbours some
    centimetres away, so subdivision alone rounds it off. In the plan and side
    photographs it is a crisp line all the way to the slot.
    """
    mesh = body.data
    n = len(mesh.vertices)
    co = np.empty(n * 3)
    mesh.vertices.foreach_get("co", co)
    x, y = co[0::3], co[1::3]
    course = np.zeros(n, np.int32)
    mesh.attributes["CourseV"].data.foreach_get("value", course)
    edges = np.empty(len(mesh.edges) * 2, np.int32)
    mesh.edges.foreach_get("vertices", edges)
    a, b = edges[0::2], edges[1::2]
    start, full, end = CREST_SPAN
    middle = 0.5 * (x[a] + x[b])
    along = (
        (course[a] == CREST_COURSE)
        & (course[b] == CREST_COURSE)
        & (y[a] * y[b] > 0)
        & (middle > start)
        & (middle < end)
    )
    layer = mesh.attributes.get("crease_edge") or mesh.attributes.new("crease_edge", "FLOAT", "EDGE")
    crease = np.zeros(len(mesh.edges), np.float32)
    layer.data.foreach_get("value", crease)
    crease[along] = CREST_CREASE * np.clip((middle[along] - start) / (full - start), 0.0, 1.0)
    layer.data.foreach_set("value", crease)
    mesh.update()
    return int(along.sum())

