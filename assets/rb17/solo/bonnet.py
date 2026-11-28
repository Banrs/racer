"""One fair forebody mould spanning the lamp seat, bonnet shoulder and front return."""

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from scipy.interpolate import BSpline, CubicSpline
from scipy.sparse import diags, eye, kron, vstack
from scipy.sparse.linalg import lsqr
from wheel_forms import ease

AXIS = np.array([0.64, 0.77])
AXIS /= np.linalg.norm(AXIS)
ACROSS = np.array([-AXIS[1], AXIS[0]])


def knots(values):
    return np.r_[[values[0]] * 3, values, [values[-1]] * 3]


class Bonnet:
    def __init__(self, body, out, inn):
        mid = (out + inn) * 0.5
        s = mid[:, :2] @ AXIS
        self.ends = s[[0, -1]]
        self.mid = CubicSpline(s, mid[:, :2] @ ACROSS, bc_type="natural")
        self.zmid = CubicSpline(s, mid[:, 2], bc_type="natural")
        self.sk = knots(
            np.unique(
                np.r_[
                    s[0] - 0.23,
                    s[0] - 0.13,
                    s[0] - 0.065,
                    s[0],
                    np.linspace(s[0] + 0.045, s[-1] - 0.15, 12),
                    s[-1] - 0.095,
                    s[-1] - 0.057,
                    s[-1] - 0.025,
                    s[-1] + 0.007,
                    s[-1] + 0.05,
                    s[-1] + 0.11,
                    s[-1] + 0.19,
                ]
            )
        )
        self.dk = knots(
            [
                -0.22,
                -0.16,
                -0.112,
                -0.074,
                -0.045,
                -0.024,
                0.0,
                0.023,
                0.046,
                0.072,
                0.108,
                0.16,
                0.22,
            ]
        )
        self.ns = len(self.sk) - 4
        self.nd = len(self.dk) - 4
        bpy.context.view_layer.update()
        tree = BVHTree.FromObject(body, bpy.context.evaluated_depsgraph_get())
        us = []
        vs = []
        zs = []
        weights = []
        # Broad, regular reference cross sections carry the nose roll and body
        # margin into the mould. The optical die locates the two real seat edges.
        for u in np.arange(self.sk[0], self.sk[-1] + 0.001, 0.016):
            for v in np.arange(-0.21, 0.211, 0.010):
                xy = self.xy(u, v)
                start = Vector((float(xy[0]), float(xy[1]), 1.1))
                p, n, _, _ = tree.ray_cast(start, Vector((0, 0, -1)), 0.96)
                if p is None or n.z < 0.27:
                    continue
                h = self.reference(u)
                if abs(p.z - h) > 0.17:
                    continue
                active = ease((u - s[0] + 0.065) / 0.10) * ease(
                    (s[-1] + 0.07 - u) / 0.13
                )
                w = 1.0 - 0.91 * active * (1 - ease((abs(v) - 0.021) / 0.06))
                us.append(u)
                vs.append(v)
                zs.append(p.z)
                weights.append(w)
        for rail in (out, inn):
            q, d = self.develop(rail[:, :2])
            for u, v, h in zip(q, d, rail[:, 2]):
                us.append(u)
                vs.append(v)
                zs.append(h)
                weights.append(5.0)
        us = np.asarray(us)
        vs = np.asarray(vs)
        w = np.asarray(weights)
        lattice = BSpline.design_matrix(
            np.clip(us, self.sk[0], self.sk[-1]), self.sk, 3
        )
        cross = BSpline.design_matrix(np.clip(vs, self.dk[0], self.dk[-1]), self.dk, 3)
        from scipy.sparse import csr_matrix

        mat = csr_matrix(
            (lattice.toarray()[:, :, None] * cross.toarray()[:, None, :]).reshape(
                len(us), -1
            )
        )

        def d2(k):
            g = np.convolve(k[1:-1], np.ones(3) / 3, mode="valid")
            dl = np.diff(g)[:-1]
            dr = np.diff(g)[1:]
            return diags(
                (dr / (dl + dr), -np.ones(len(dl)), dl / (dl + dr)),
                (0, 1, 2),
                shape=(len(dl), len(g)),
            )

        # The section and longitudinal slopes are coupled through one tensor
        # field. The regularizer acts in physical knot spacing across the panel.
        smooth = vstack(
            (kron(d2(self.sk), eye(self.nd)), kron(eye(self.ns), d2(self.dk)))
        )
        A = vstack((diags(w) @ mat, 0.68 * smooth)).tocsr()
        self.coeff = lsqr(
            A,
            np.r_[np.asarray(zs) * w, np.zeros(smooth.shape[0])],
            atol=1e-11,
            btol=1e-11,
            iter_lim=1500,
        )[0].reshape(self.ns, self.nd)
        self.tree = tree

    def extension(self, spline, u):
        at = np.clip(u, *self.ends)
        return spline(at) + (u - at) * spline(at, 1)

    def reference(self, u):
        return self.extension(self.zmid, u)

    def develop(self, xy):
        p = np.array(xy, copy=True)
        p[..., 1] = abs(p[..., 1])
        u = p @ AXIS
        return u, p @ ACROSS - self.extension(self.mid, u)

    def xy(self, u, d):
        return (
            np.asarray(u)[..., None] * AXIS
            + (self.extension(self.mid, u) + d)[..., None] * ACROSS
        )

    def height(self, xy):
        q, p = self.develop(np.atleast_2d(xy))
        u = BSpline.design_matrix(
            np.clip(q, self.sk[0], self.sk[-1]), self.sk, 3
        ).toarray()
        d = BSpline.design_matrix(
            np.clip(p, self.dk[0], self.dk[-1]), self.dk, 3
        ).toarray()
        return np.einsum("ij,jk,ik->i", u, self.coeff, d)

    def form(self, body):
        p = np.array([v.co[:] for v in body.data.vertices])
        u, d = self.develop(p[:, :2])
        extent = (
            ease((u - self.ends[0] + 0.14) / 0.082)
            * ease((self.ends[1] + 0.15 - u) / 0.090)
            * (1 - ease((abs(d) - 0.092) / 0.065))
        )
        active = np.flatnonzero((extent > 0.000001) & (p[:, 2] > 0.27))
        dest = self.height(p[active, :2])
        for i, z in zip(active, dest):
            x, y, h = p[i]
            hit, n, _, _ = self.tree.ray_cast(
                Vector((x, y, 1.1)), Vector((0, 0, -1)), 0.93
            )
            if hit is None or n.z < 0.20:
                continue
            depth = hit.z - h
            if depth < -0.012 or depth > 0.057:
                continue
            # Paired inner courses follow the same upper mould. The lower face
            # of the separate nose/wing receives no displacement.
            w = (
                extent[i]
                * (1 - ease((depth - 0.022) / 0.035))
                * ease((n.z - 0.20) / 0.30)
            )
            p[i, 2] += w * (z - hit.z)
        body.data.vertices.foreach_set("co", np.asarray(p, dtype="f4").ravel())
        body.data.update()
