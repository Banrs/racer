"""A slab displaced along its normal by a smooth scalar field (steps, recesses, vents)."""

import numpy as np


class Displaced:
    def __init__(self, slab, depth, step=2e-4):
        """depth(u, v, P) -> metres to move against the slab's oriented normal (sign * n)."""
        self.slab = slab
        self.depth = depth
        self.step = step
        self.name = slab.name
        self.u_creases = slab.u_creases
        self.v_creases = slab.v_creases
        self.u_breaks = slab.u_breaks
        self.v_breaks = slab.v_breaks
        self.marks = slab.marks
        self.sign = 1.0

    @property
    def domain(self):
        return self.slab.domain

    def clamp(self, u, v):
        return self.slab.clamp(u, v)

    def at(self, u, v):
        u, v = np.atleast_1d(np.asarray(u, float)), np.atleast_1d(np.asarray(v, float))
        p, n, _, _ = self.slab.frame(u, v)
        return p - (self.sign * self.depth(u, v, p))[:, None] * n

    def frame(self, u, v):
        u, v = np.atleast_1d(np.asarray(u, float)), np.atleast_1d(np.asarray(v, float))
        h = self.step
        u0, u1, v0, v1 = self.domain
        ua, ub = np.clip(u - h, u0, u1), np.clip(u + h, u0, u1)
        va, vb = np.clip(v - h, v0, v1), np.clip(v + h, v0, v1)
        su = (self.at(ub, v) - self.at(ua, v)) / (ub - ua)[:, None]
        sv = (self.at(u, vb) - self.at(u, va)) / (vb - va)[:, None]
        n = np.cross(su, sv)
        n /= np.maximum(1e-12, np.linalg.norm(n, axis=1, keepdims=True))
        return self.at(u, v), n, su, sv

