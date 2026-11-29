"""The full outer nose roll, including the upper lamp land and concave wheel-side cheek."""

from pathlib import Path
import numpy as np
from scipy.interpolate import BSpline, CubicSpline
from bonnet import AXIS, ACROSS
from wheel_forms import ease


class ShoulderPress:
    def __init__(self, rail):
        with np.load(Path(__file__).with_name("package") / "nose-press.npz") as f:
            self.u = f["stationKnots"]
            self.a = f["angleKnots"]
            self.r = f["sectionRadius"]
            self.offset = f["originOffset"]
        s = rail[:, :2] @ AXIS
        self.ends = s[[0, -1]]
        self.lateral = CubicSpline(s, rail[:, :2] @ ACROSS, bc_type="natural")
        self.height = CubicSpline(s, rail[:, 2], bc_type="natural")
        self.lamp_angle = np.arctan2(self.offset[1], self.offset[0])
        self.lamp_radius = np.linalg.norm(self.offset)

    def extended(self, func, u):
        t = np.clip(u, *self.ends)
        return func(t) + (u - t) * func(t, 1)

    def radius(self, u, angle):
        y = BSpline.design_matrix(
            np.clip(angle, self.a[0], self.a[-1]), self.a, 3
        ).toarray()
        return np.einsum("ij,jk,ik->i", u, self.r, y)

    def form(self, body):
        mesh = body.data
        p = np.array([v.co[:] for v in mesh.vertices])
        s = p[:, :2].copy()
        s[:, 1] = np.abs(s[:, 1])
        u = s @ AXIS
        sel = np.flatnonzero(
            (u > self.u[0]) & (u < self.u[-1]) & (p[:, 0] < -1.93) & (p[:, 2] > 0.255)
        )
        q = p[sel]
        u = u[sel]
        c = self.extended(self.lateral, u)
        z = self.extended(self.height, u)
        dy = s[sel] @ ACROSS - c + self.offset[0]
        dz = q[:, 2] - z + self.offset[1]
        angle = np.arctan2(dz, dy)
        radius = np.hypot(dy, dz)
        ub = BSpline.design_matrix(u, self.u, 3).toarray()
        wanted = self.radius(ub, angle)
        # Enforce the actual optical-edge datum at each section. The radius
        # away from it is the continuous physical tool surface.
        at_lamp = self.radius(ub, np.full(len(u), self.lamp_angle))
        wanted += (self.lamp_radius - at_lamp) * np.exp(
            -(((angle - self.lamp_angle) / 0.50) ** 2)
        )
        fade = ease((u - self.u[0]) / 0.065) * ease((self.u[-1] - u) / 0.072)
        fade *= ease((angle + 0.345) / 0.22) * (
            1 - ease((angle - self.lamp_angle) / 0.17)
        )
        # Preserve the thin rolled backing and the inside of the front wing.
        # Interior sheets more than 24 mm from the exterior have their own
        # physical tooling. The outer skin and its turn move as one section.
        fade *= 1.0 - ease((np.abs(wanted - radius) - 0.023) / 0.016)
        optical = mesh.attributes.get("Optical seat")
        if optical:
            support = np.empty(len(mesh.vertices), np.float32)
            optical.data.foreach_get("value", support)
            fade *= 1.0 - np.clip(support[sel], 0, 1)
        d = (wanted - radius) * fade
        q[:, :2] += (
            d[:, None]
            * np.cos(angle)[:, None]
            * ACROSS[None, :]
            * np.c_[np.ones(len(q)), np.sign(q[:, 1])]
        )
        q[:, 2] += d * np.sin(angle)
        p[sel] = q
        mesh.vertices.foreach_set("co", np.asarray(p, dtype="f4").ravel())
        mesh.update()
