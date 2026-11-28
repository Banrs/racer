"""Correct regions of the coachwork cage onto surfaces checked against the photographs.

The cage, its connections and its folded returns stay as they are. Each skin vertex is
cast along its own normal onto the checked surface, so the rows keep their spacing while
the soft roll of the old shoulder gathers at the measured edge. Returns, walls and lips
beside the skin follow with the same local displacement, which fades out at the border
of the region.
"""

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from scipy import sparse
from scipy.sparse.csgraph import dijkstra

import body as skins

REACH = 0.06  # skin vertices farther than this from the checked surface are left alone
FOLLOW = 0.09  # returns and walls take the displacement of the skin they hang from, up to this far along the mesh
LID, LOWER_LIP = 26, 27  # course numbers of the two lips of the crown slot in the rear panel
SLOT = (1.105, 2.06)  # stations where the slot is cut
# Below the slot the lower skin keeps its place under the lid, then joins the checked surface.
UNDER_LID = (1.0, 0.85, 0.65, 0.45, 0.25, 0.10)
FADE = 0.05  # width of the fade at the forward and aft borders of the region
OUTWARD = np.array([0.0, -0.6, 0.8])  # every face of the left-side target looks this way


def ease(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def target():
    points, valid = skins.rear_clam_target()
    rows, columns = valid.shape
    index = np.arange(rows * columns).reshape(rows, columns)
    quads = np.stack((index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]), -1)
    quads = quads[valid[:-1, :-1] & valid[1:, :-1] & valid[1:, 1:] & valid[:-1, 1:]]
    vertices = points.reshape(-1, 3)
    normal = np.cross(vertices[quads[:, 2]] - vertices[quads[:, 0]], vertices[quads[:, 3]] - vertices[quads[:, 1]])
    normal /= np.maximum(1e-12, np.linalg.norm(normal, axis=1, keepdims=True))
    normal[normal @ OUTWARD < 0] *= -1
    tree = BVHTree.FromPolygons([tuple(v) for v in vertices], [tuple(int(i) for i in q) for q in quads])
    return tree, normal


def attribute(mesh, name, kind):
    values = np.zeros(len(mesh.vertices), kind)
    mesh.attributes[name].data.foreach_get("value", values)
    return values


def rear_clamshell(body):
    tree, face_normal = target()
    mesh = body.data
    n = len(mesh.vertices)
    co = np.empty(n * 3)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    vertex_normal = np.empty(n * 3)
    mesh.vertex_normals.foreach_get("vector", vertex_normal)
    vertex_normal = vertex_normal.reshape(-1, 3)
    course = attribute(mesh, "CourseV", np.int32)
    station = attribute(mesh, "Frame station m", np.float32)
    formed = attribute(mesh, "Rear formed section", np.int32) > 0
    folds = formed & (course == 0)  # the folded laminate of the slot lips: never skin
    edges = np.empty(len(mesh.edges) * 2, np.int32)
    mesh.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)
    length = np.linalg.norm(co[edges[:, 0]] - co[edges[:, 1]], axis=1)
    graph = sparse.coo_matrix((np.maximum(length, 1e-6), (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()

    shift = np.zeros((n, 3))
    skin = np.zeros(n, bool)
    cast = 0
    zone = (np.abs(co[:, 1]) > 0.02) & (co[:, 0] > 0.20) & (co[:, 0] < 2.25)
    for i in np.flatnonzero(zone & ~folds):
        mirror = np.array([1.0, -np.sign(co[i, 1]), 1.0])  # to the left side and back
        p, vn = co[i] * mirror, vertex_normal[i] * mirror
        hit, _, face, _ = tree.ray_cast(Vector(p + REACH * vn), Vector(-vn), 2 * REACH)
        if hit is not None and face_normal[face] @ vn > 0.5:
            shift[i], skin[i] = (np.array(hit) - p) * mirror, True
            cast += 1
            continue
        # Beside the checked surface (at a trim): keep to its tangent plane.
        near, _, face, _ = tree.find_nearest(Vector(p), REACH)
        if near is not None and face_normal[face] @ vn > 0.5:
            shift[i] = -((p - np.array(near)) @ face_normal[face]) * face_normal[face] * mirror
            skin[i] = True
    # The crown slot keeps its section: the lower lip and the skin just under the lid
    # move with the lid's edge.
    slot = formed & (station > SLOT[0] - 1e-4) & (station < SLOT[1])
    lid = {(round(float(station[i]), 4), co[i, 1] > 0): i for i in np.flatnonzero(slot & (course == LID) & skin)}
    for i in np.flatnonzero(slot & (course >= LOWER_LIP) & (course < LOWER_LIP + len(UNDER_LID))):
        edge = lid.get((round(float(station[i]), 4), co[i, 1] > 0))
        if edge is not None:
            w = UNDER_LID[course[i] - LOWER_LIP]
            shift[i] = w * shift[edge] + (1 - w) * shift[i]
            skin[i] = True
    # Folded returns, lips and walls ride with the skin they hang from.
    sources = np.flatnonzero(skin)
    distance, _, origin = dijkstra(graph, directed=False, indices=sources, min_only=True,
                                   return_predecessors=True, limit=FOLLOW)
    rest = np.flatnonzero(zone & ~skin & np.isfinite(distance))
    shift[rest] = shift[origin[rest]] * ease(1.5 - 1.5 * distance[rest] / FOLLOW)[:, None]
    shift *= (ease((co[:, 0] - 0.30) / FADE) * ease((2.20 - co[:, 0]) / FADE))[:, None]
    co += shift
    moved = np.linalg.norm(shift, axis=1)
    mesh.vertices.foreach_set("co", co.astype("f4").ravel())
    mesh.update()
    used = moved > 1e-5
    return {
        "vertices": int(used.sum()),
        "castAlongNormal": cast,
        "meanMoveMM": round(float(1000 * moved[used].mean()), 2),
        "maxMoveMM": round(float(1000 * moved.max()), 1),
    }
