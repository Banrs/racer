"""The earlier R57 skin as a weak fitting prior (authoring only, never read by the build).

Its outlines are registered to the photographs but its surfaces are uneven, so new
slabs take from it only what fairness lets through: point-to-plane attraction.
"""

import numpy as np
import bpy  # noqa: F401  (mathutils ships inside the bpy module)
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from scipy.spatial import cKDTree


class Prior:
    def __init__(self, path, key="coach", materials=(0,), mirror_to_left=True):
        with np.load(path) as data:
            v = data[key + "_v"].astype(float)
            t = data[key + "_t"]
            m = data[key + "_m"]
        t = t[np.isin(m, materials)]
        if mirror_to_left:
            # Work on the photographed (left, y < 0) side; the model is symmetric.
            pass
        self.v, self.t = v, t
        a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
        normal = np.cross(b - a, c - a)
        area = np.linalg.norm(normal, axis=1)
        keep = area > 1e-12
        self.centre = ((a + b + c) / 3)[keep]
        self.normal = normal[keep] / area[keep, None]
        self.tree = cKDTree(self.centre)
        self.bvh = BVHTree.FromPolygons([tuple(p) for p in v], [tuple(int(i) for i in f) for f in t])

    def ray(self, origin, direction, distance=5.0):
        hit, normal, _, d = self.bvh.ray_cast(Vector(origin), Vector(direction), distance)
        return (None, None) if hit is None else (np.array(hit), np.array(normal))

    def top(self, x, y, z_from=1.4):
        """Height of the first surface met looking straight down at (x, y); nan if none."""
        hit, _ = self.ray((x, y, z_from), (0, 0, -1))
        return np.nan if hit is None else hit[2]

    def side(self, x, z, y_from=-1.4):
        """Signed y of the first surface met looking inward along +y at (x, z); nan if none."""
        hit, _ = self.ray((x, y_from, z), (0, 1 if y_from < 0 else -1, 0))
        return np.nan if hit is None else hit[1]

    def attract(self, fit, u, v, weight=1.0, reach=0.03, agreement=0.6, flip=False):
        """Point-to-plane pull of slab samples toward the nearest agreeing prior facet."""
        slab = fit.slab
        p, n, _, _ = slab.frame(u, v)
        if flip:
            n = -n
        distance, index = self.tree.query(p, distance_upper_bound=reach)
        ok = np.isfinite(distance)
        index = np.where(ok, index, 0)
        ok &= (self.normal[index] * n).sum(1) > agreement
        if ok.any():
            fit.plane(np.asarray(u)[ok], np.asarray(v)[ok], self.normal[index[ok]],
                      self.centre[index[ok]], weight)
        gap = ((p - self.centre[index]) * self.normal[index]).sum(1)
        return ok, gap
