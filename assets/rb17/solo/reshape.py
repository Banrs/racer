"""Correct regions of the coachwork cage onto surfaces checked against the photographs.

The cage, its connections and its folded returns stay as they are. Skin vertices move
along the normal onto the checked surface; the returns, walls and lips beside them
follow with the same local displacement, which fades out at the border of the region.
"""

import numpy as np
import shapely
from scipy.spatial import cKDTree

import body as skins

REACH = 0.06  # skin vertices farther than this from the checked surface are left alone
FOLLOW = 0.09  # returns and walls take the displacement of skin vertices within this
FADE = 0.05  # width of the fade at the forward and aft borders of the region


def ease(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def rear_clamshell(body):
    slab, domain = skins.rear_clam_domain()
    u0, u1, v0, v1 = slab.domain
    U, V = (a.ravel() for a in np.meshgrid(np.linspace(u0, u1, 300), np.linspace(v0, v1, 240), indexing="ij"))
    inside = shapely.contains_xy(domain, U, V)
    U, V = U[inside], V[inside]
    surface, normal, _, _ = slab.frame(U, V)
    normal = -normal  # outward on the left side
    tree = cKDTree(surface)

    mesh = body.data
    n = len(mesh.vertices)
    co = np.empty(n * 3)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    vertex_normal = np.empty(n * 3)
    mesh.vertex_normals.foreach_get("vector", vertex_normal)
    vertex_normal = vertex_normal.reshape(-1, 3)
    moved = np.zeros(n)
    for hand in (-1.0, 1.0):
        side = np.flatnonzero((co[:, 1] * hand > 0.02) & (co[:, 0] > 0.20) & (co[:, 0] < 2.25))
        p = co[side] * [1, -hand, 1]  # as on the left
        vn = vertex_normal[side] * [1, -hand, 1]
        distance, k = tree.query(p)
        skin = (distance < REACH) & ((vn * normal[k]).sum(1) > 0.5)
        # Onto the tangent plane of the nearest surface sample: a move along the normal only.
        shift = np.zeros_like(p)
        shift[skin] = -((p[skin] - surface[k[skin]]) * normal[k[skin]]).sum(1)[:, None] * normal[k[skin]]
        # Folded returns, lips and walls ride with the skin beside them.
        guide = cKDTree(p[skin])
        rest = np.flatnonzero(~skin)
        near_d, near_k = guide.query(p[rest], k=6, distance_upper_bound=FOLLOW)
        weight = np.where(np.isfinite(near_d), 1.0 / np.maximum(near_d, 1e-4) ** 2, 0.0)
        near_k = np.where(np.isfinite(near_d), near_k, 0)
        total = weight.sum(1)
        blend = (weight[:, :, None] * shift[skin][near_k]).sum(1) / np.maximum(total, 1e-12)[:, None]
        shift[rest] = blend * ease(1.5 - near_d.min(1) / FOLLOW * 1.5)[:, None] * (total > 0)[:, None]
        border = ease((p[:, 0] - 0.30) / FADE) * ease((2.20 - p[:, 0]) / FADE)
        shift *= border[:, None]
        co[side] += shift * [1, -hand, 1]
        moved[side] = np.linalg.norm(shift, axis=1)
    mesh.vertices.foreach_set("co", co.astype("f4").ravel())
    mesh.update()
    used = moved > 1e-5
    return {
        "vertices": int(used.sum()),
        "meanMoveMM": round(float(1000 * moved[used].mean()), 2),
        "maxMoveMM": round(float(1000 * moved.max()), 1),
    }
