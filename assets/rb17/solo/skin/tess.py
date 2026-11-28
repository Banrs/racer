"""Tessellate trimmed slabs: a regular parameter grid inside, stitched to exact trim edges.

Trims are closed polygons in the slab's (u, v) domain. The interior keeps the quad
grid of the chosen sample lines; a constrained Delaunay band joins it to the trim
boundary, whose vertices are spaced by true length on the surface. Normals are the
exact surface normals, taken per face corner so that creases stay crisp.
"""

from dataclasses import dataclass, field

import numpy as np
import shapely
import triangle
from shapely.geometry import Polygon, box

TOL = 1e-7


@dataclass
class Mesh:
    P: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    faces: list = field(default_factory=list)
    normals: list = field(default_factory=list)  # per face: (len(face), 3)
    tags: list = field(default_factory=list)  # per face: material/part tag
    uv: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    arcs: list = field(default_factory=list)  # boundary arcs: dict(tag, index, closed)

    def add(self, other):
        offset = len(self.P)
        self.P = np.vstack((self.P, other.P))
        self.uv = np.vstack((self.uv, other.uv)) if len(other.uv) == len(other.P) else self.uv
        self.faces += [[i + offset for i in f] for f in other.faces]
        self.normals += other.normals
        self.tags += other.tags
        for arc in other.arcs:
            self.arcs.append({**arc, "index": [i + offset for i in arc["index"]]})
        return self

    def mirrored(self):
        out = Mesh(self.P * [1, -1, 1], [f[::-1] for f in self.faces],
                   [n[::-1] * [1, -1, 1] for n in self.normals], list(self.tags))
        return out

    def weld(self, tolerance=2e-6):
        """Merge coincident vertices (shared slab borders, mirror seam)."""
        key = np.round(self.P / tolerance).astype(np.int64)
        _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
        inverse = inverse.ravel()
        self.P = self.P[first]
        faces, normals, tags = [], [], []
        for f, n, t in zip(self.faces, self.normals, self.tags):
            g = [int(inverse[i]) for i in f]
            if len(set(g)) == len(g):
                faces.append(g)
                normals.append(n)
                tags.append(t)
        self.faces, self.normals, self.tags = faces, normals, tags
        self.uv = np.zeros((0, 2))
        self.arcs = []
        return self

    @property
    def triangles(self):
        return sum(len(f) - 2 for f in self.faces)


class Trimmed:
    def __init__(self, slab, us, vs, flip=False, tag="paint"):
        self.slab = slab
        u0, u1, v0, v1 = slab.domain
        self.us = np.unique(np.clip(np.r_[us, slab.u_creases, u0, u1], u0, u1))
        self.vs = np.unique(np.clip(np.r_[vs, slab.v_creases, v0, v1], v0, v1))
        self.flip = flip
        self.tag = tag
        self.region = box(u0, v0, u1, v1)
        self.sources = {}
        self.named = {}
        self.fixed = set()

    # -- trimming -------------------------------------------------------------------
    def _polygon(self, name, points):
        polygon = Polygon(np.asarray(points, float))
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        self.sources[name] = polygon.boundary
        return polygon

    def keep(self, name, points):
        self.region = self.region.intersection(self._polygon(name, points))
        return self

    def cut(self, name, points, fixed=False):
        """Remove a polygon. fixed keeps its vertices as given (to meet a ring built elsewhere)."""
        self.region = self.region.difference(self._polygon(name, points))
        if fixed:
            self.fixed.add(name)
        return self

    def name_edge(self, name, points):
        """Give part of a trim boundary its own name (for a lip of its own)."""
        from shapely.geometry import LineString

        self.named[name] = LineString(np.asarray(points, float))
        return self

    def window(self, u0, u1, v0, v1):
        self.region = self.region.intersection(box(u0, v0, u1, v1))
        return self

    # -- boundary -------------------------------------------------------------------
    def _segment_tag(self, a, b):
        mid = shapely.Point((a + b) / 2)
        u0, u1, v0, v1 = self.slab.domain
        for name, value, axis in (("u0", u0, 0), ("u1", u1, 0), ("v0", v0, 1), ("v1", v1, 1)):
            if abs(a[axis] - value) < TOL and abs(b[axis] - value) < TOL:
                return name
        for name, line in self.named.items():
            if line.distance(mid) < 1e-6:
                return name
        best, distance = "window", 1e-6
        for name, line in self.sources.items():
            d = line.distance(mid)
            if d < distance:
                best, distance = name, d
        return best

    def _resample(self, ring, edge):
        """Split a closed ring into tagged arcs and space their vertices."""
        slab = self.slab
        pts = np.asarray(ring.coords)[:-1]
        n = len(pts)
        tags = [self._segment_tag(pts[i], pts[(i + 1) % n]) for i in range(n)]
        P = slab.at(pts[:, 0], pts[:, 1])
        d_in = P - np.roll(P, 1, axis=0)
        d_out = np.roll(P, -1, axis=0) - P
        cosine = (d_in * d_out).sum(1) / np.maximum(
            1e-18, np.linalg.norm(d_in, axis=1) * np.linalg.norm(d_out, axis=1))
        corner = cosine < np.cos(np.radians(38.0))
        for i in range(n):
            if tags[i] != tags[i - 1]:
                corner[i] = True
        # Crease iso-lines must meet the boundary at a vertex.
        for axis, values in ((0, slab.u_creases), (1, slab.v_creases)):
            for value in values:
                corner |= np.abs(pts[:, axis] - value) < TOL
        starts = np.flatnonzero(corner)
        arcs = []
        if len(starts) == 0:
            order = np.r_[np.arange(n), 0]
            arcs.append((tags[0], pts[order], True))
        else:
            for a, b in zip(starts, np.r_[starts[1:], starts[0] + n]):
                order = np.arange(a, b + 1) % n
                arcs.append((tags[a], pts[order], False))
        out = []
        for tag, line, closed in arcs:
            if tag in self.fixed:
                new = line
            elif tag in ("u0", "u1", "v0", "v1"):
                axis = 1 if tag[0] == "u" else 0
                grid = self.vs if axis == 1 else self.us
                lo, hi = sorted((line[0, axis], line[-1, axis]))
                inner = grid[(grid > lo + TOL) & (grid < hi - TOL)]
                if line[0, axis] > line[-1, axis]:
                    inner = inner[::-1]
                new = np.repeat(line[:1], len(inner) + 2, axis=0)
                new[1:-1, axis] = inner
                new[-1] = line[-1]
            else:
                Q = slab.at(line[:, 0], line[:, 1])
                s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
                count = max(3 if closed else 1, int(round(s[-1] / edge)))
                target = np.linspace(0, s[-1], count + 1)
                new = np.column_stack([np.interp(target, s, line[:, k]) for k in range(2)])
                new[0], new[-1] = line[0], line[-1]
            out.append((tag, new, closed))
        return out

    # -- mesh -----------------------------------------------------------------------
    def build(self, edge=0.012, clearance=0.5, lips=None):
        slab = self.slab
        region = self.region
        if region.is_empty:
            return Mesh()
        polygons = list(region.geoms) if hasattr(region, "geoms") else [region]
        polygons = [p for p in polygons if p.geom_type == "Polygon" and p.area > 1e-9]
        vertices, segments, arcs = [], [], []
        lookup = {}

        def vertex(p):
            key = (round(p[0] / TOL), round(p[1] / TOL))
            if key not in lookup:
                lookup[key] = len(vertices)
                vertices.append((float(p[0]), float(p[1])))
            return lookup[key]

        for polygon in polygons:
            for ring in [polygon.exterior, *polygon.interiors]:
                for tag, line, closed in self._resample(ring, edge):
                    index = [vertex(p) for p in line]
                    for a, b in zip(index[:-1], index[1:]):
                        if a != b:
                            segments.append((a, b))
                    arcs.append({"tag": tag, "index": index, "closed": closed})
        # Interior grid nodes that keep clear of the trim boundary.
        U, V = np.meshgrid(self.us, self.vs, indexing="ij")
        du = np.gradient(self.us)[:, None] * np.ones_like(U)
        dv = np.gradient(self.vs)[None, :] * np.ones_like(V)
        inside = shapely.contains_xy(region, U, V)
        distance = shapely.distance(shapely.points(U, V), region.boundary)
        nodes = inside & (distance > clearance * np.minimum(du, dv))
        for i, j in zip(*np.nonzero(nodes)):
            vertex((U[i, j], V[i, j]))
        points = np.asarray(vertices)
        # Crease iso-lines become constrained edges so no triangle straddles a kink.
        for axis, values in ((0, slab.u_creases), (1, slab.v_creases)):
            for value in values:
                on = np.flatnonzero(np.abs(points[:, axis] - value) < TOL)
                on = on[np.argsort(points[on, 1 - axis])]
                for a, b in zip(on[:-1], on[1:]):
                    mid = (points[a] + points[b]) / 2
                    if region.contains(shapely.Point(mid)):
                        segments.append((int(a), int(b)))
        segments = np.unique(np.sort(np.asarray(segments), axis=1), axis=0)
        result = triangle.triangulate({"vertices": points, "segments": segments}, "p")
        points = result["vertices"]
        tris = result["triangles"]
        centroid = points[tris].mean(1)
        tris = tris[shapely.contains_xy(region, centroid[:, 0], centroid[:, 1])]
        # Pair the triangles of whole grid cells back into quads.
        iu = np.searchsorted(self.us, points[:, 0] - TOL)
        iv = np.searchsorted(self.vs, points[:, 1] - TOL)
        on_grid = (
            (iu < len(self.us)) & (iv < len(self.vs))
            & (np.abs(self.us[np.minimum(iu, len(self.us) - 1)] - points[:, 0]) < TOL)
            & (np.abs(self.vs[np.minimum(iv, len(self.vs) - 1)] - points[:, 1]) < TOL)
        )
        faces = []
        cells = {}
        for t in tris:
            if on_grid[t].all():
                i0, j0 = iu[t].min(), iv[t].min()
                if iu[t].max() - i0 <= 1 and iv[t].max() - j0 <= 1:
                    cells.setdefault((i0, j0), []).append(t)
                    continue
            faces.append([int(i) for i in t])
        for (i0, j0), pair in cells.items():
            corners = {}
            for t in pair:
                for k in t:
                    corners[(iu[k] - i0, iv[k] - j0)] = int(k)
            if len(pair) == 2 and len(corners) == 4:
                faces.append([corners[0, 0], corners[1, 0], corners[1, 1], corners[0, 1]])
            else:
                faces.extend([int(i) for i in t] for t in pair)
        mesh = Mesh()
        mesh.uv = points
        mesh.P = slab.at(points[:, 0], points[:, 1])
        sign = -1.0 if self.flip else 1.0
        for f in faces:
            uv = points[f]
            # Counter-clockwise in (u, v) faces along Su x Sv.
            area = 0.5 * sum(uv[k, 0] * uv[(k + 1) % len(f), 1] - uv[(k + 1) % len(f), 0] * uv[k, 1]
                             for k in range(len(f)))
            if (area < 0) != self.flip:
                f = f[::-1]
                uv = uv[::-1]
            inner = uv + 2e-4 * (uv.mean(0) - uv)
            mesh.faces.append(f)
            mesh.normals.append(sign * slab.frame(inner[:, 0], inner[:, 1])[1])
            mesh.tags.append(self.tag)
        mesh.arcs = arcs
        for name, profile in (lips or {}).items():
            for arc in arcs:
                if arc["tag"] == name:
                    self._lip(mesh, arc, profile)
        return mesh

    # -- returns along trim edges -----------------------------------------------------
    def _lip(self, mesh, arc, profile):
        """Sweep a profile along a trim edge: rows of (reach, depth, tag) from the edge.

        reach runs in the surface, away from the kept material; depth runs against the
        outward normal. Consecutive rows are joined by quads.
        """
        slab = self.slab
        index = arc["index"]
        closed = arc["closed"] or index[0] == index[-1]
        ring = index[:-1] if closed and index[0] == index[-1] else index
        uv = mesh.uv[ring]
        p, n, su, sv = slab.frame(uv[:, 0], uv[:, 1])
        n = -n if self.flip else n
        if closed:
            t = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
        else:
            t = np.gradient(p, axis=0)
        t /= np.maximum(1e-12, np.linalg.norm(t, axis=1, keepdims=True))
        h = np.cross(t, n)
        h /= np.maximum(1e-12, np.linalg.norm(h, axis=1, keepdims=True))
        # Orient h away from the kept surface.
        k = len(ring) // 2
        duv, *_ = np.linalg.lstsq(np.column_stack((su[k], sv[k])), h[k], rcond=None)
        probe = uv[k] + 1e-4 * duv / max(1e-12, np.linalg.norm(duv))
        if self.region.contains(shapely.Point(probe)):
            h = -h
        rows = [np.asarray(ring)]
        row_normals = [n]
        previous = (0.0, 0.0)
        for reach, depth, tag in profile["rows"]:
            start = len(mesh.P)
            mesh.P = np.vstack((mesh.P, p + reach * h - depth * n))
            mesh.uv = np.vstack((mesh.uv, np.full((len(ring), 2), np.nan)))
            slope = np.arctan2(depth - previous[1], reach - previous[0])
            row_normals.append(np.cos(slope) * n + np.sin(slope) * h)
            rows.append(np.arange(start, start + len(ring)))
            previous = (reach, depth)
        tags = [row[2] for row in profile["rows"]]
        count = len(ring)
        last = count if closed else count - 1
        for r in range(len(rows) - 1):
            a, b = rows[r], rows[r + 1]
            # Smooth rolls share normals between rows; a sharp row starts its own.
            na = row_normals[r + 1] if profile.get("sharp", ()) and r in profile["sharp"] else row_normals[r]
            nb = row_normals[r + 1]
            if r > 0 and not (profile.get("sharp", ()) and r in profile["sharp"]):
                na = 0.5 * (row_normals[r] + row_normals[r + 1])
                na /= np.linalg.norm(na, axis=1, keepdims=True)
            for i in range(last):
                j = (i + 1) % count
                face = [int(a[i]), int(a[j]), int(b[j]), int(b[i])]
                normals = np.array([na[i], na[j], nb[j], nb[i]])
                geometric = np.cross(mesh.P[face[1]] - mesh.P[face[0]], mesh.P[face[3]] - mesh.P[face[0]])
                if (geometric * normals[0]).sum() < 0:
                    face = face[::-1]
                    normals = normals[::-1]
                mesh.faces.append(face)
                mesh.normals.append(normals)
                mesh.tags.append(tags[r])


def rolled(radius, depth, steps=3, tag="paint", wall="carbon"):
    """Lip profile: a quarter roll into the opening followed by a straight wall."""
    rows = []
    for a in np.linspace(0, np.pi / 2, steps + 1)[1:]:
        rows.append((radius * np.sin(a), radius * (1 - np.cos(a)), tag))
    if depth > 0:
        rows.append((radius, radius + depth, wall))
    return {"rows": rows}


def roll_band(slab, loop_uv, radius, flip=False, tag="paint", wall_tag="carbon", wall_depth=0.03,
              steps=6, spacing=0.012, end=np.radians(75.0)):
    """A rolled lip around a closed opening, as concentric rings on and below the slab.

    The skin leaves the slab tangentially one roll width outside the loop, turns through
    `end` on a circular section of radius(xyz), and continues as a straight wall down to
    wall_depth. Returns the band mesh and the outer ring in (u, v), which is the trim
    that the surrounding skin must be cut to (with fixed vertices).
    """
    from shapely.geometry import Polygon

    loop = np.asarray(loop_uv, float)
    if np.linalg.norm(loop[0] - loop[-1]) < 1e-9:
        loop = loop[:-1]
    closed = np.vstack((loop, loop[:1]))
    xyz = slab.at(*slab.clamp(closed[:, 0], closed[:, 1]))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]
    count = max(12, int(round(s[-1] / spacing)))
    t = np.linspace(0, s[-1], count, endpoint=False)
    uv = np.column_stack([np.interp(t, s, closed[:, k]) for k in range(2)])
    p, normal, su, sv = slab.frame(uv[:, 0], uv[:, 1])
    out = -normal if flip else normal
    tangent = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    h = np.cross(tangent, out)
    h /= np.linalg.norm(h, axis=1, keepdims=True)
    duv = np.empty((count, 2))
    for i in range(count):
        duv[i] = np.linalg.lstsq(np.column_stack((su[i], sv[i])), h[i], rcond=None)[0]
    hole = Polygon(loop).buffer(0)
    probe = uv + 1e-4 * duv / np.linalg.norm(duv, axis=1, keepdims=True)
    inward = shapely.contains_xy(hole, probe[:, 0], probe[:, 1])
    if inward.mean() > 0.5:
        h, duv = -h, -duv
    r = np.maximum(1e-4, np.asarray(radius(p), float))
    mesh = Mesh()
    rings, ring_normals = [], []
    points = []
    thetas = np.linspace(end, 0.0, steps + 1)
    outer = uv
    for theta in thetas:
        reach = r * (np.sin(end) - np.sin(theta))
        ring_uv = uv + duv * reach[:, None]
        base, n_base, _, _ = slab.frame(*slab.clamp(ring_uv[:, 0], ring_uv[:, 1]))
        n_out = -n_base if flip else n_base
        points.append(base - (r * (1.0 - np.cos(theta)))[:, None] * n_out)
        ring_normals.append(np.cos(theta) * n_out - np.sin(theta) * h)
        outer = ring_uv
    # The wall continues the roll's end tangent into the opening.
    down = -np.cos(end) * h - np.sin(end) * out
    length = np.maximum(0.004, (wall_depth - r * (1.0 - np.cos(end))) / np.sin(end))
    wall = [points[0] + down * (f * length)[:, None] for f in (1.0, 0.5)]
    points = wall + points
    ring_normals = [ring_normals[0], ring_normals[0]] + ring_normals
    tags = [wall_tag, tag] + [tag] * steps
    mesh.P = np.vstack(points)
    mesh.uv = np.full((len(mesh.P), 2), np.nan)
    for k in range(len(points) - 1):
        a, b = k * count, (k + 1) * count
        for i in range(count):
            j = (i + 1) % count
            face = [a + i, a + j, b + j, b + i]
            normals = np.array([ring_normals[k][i], ring_normals[k][j], ring_normals[k + 1][j], ring_normals[k + 1][i]])
            geometric = np.cross(mesh.P[face[1]] - mesh.P[face[0]], mesh.P[face[3]] - mesh.P[face[0]])
            if (geometric * normals.mean(0)).sum() < 0:
                face, normals = face[::-1], normals[::-1]
            mesh.faces.append(face)
            mesh.normals.append(normals)
            mesh.tags.append(tags[k])
    return mesh, outer
