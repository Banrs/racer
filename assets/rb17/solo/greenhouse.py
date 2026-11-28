"""Form the screen, gullwing doors, roof hoop and engine coaming on one transverse mould."""

from collections import defaultdict
from pathlib import Path

import bpy
import numpy as np
from scipy.interpolate import PchipInterpolator, RectBivariateSpline
from scipy.optimize import brentq
from lighting import material, new_part
from wheel_forms import ease

HERE = Path(__file__).resolve().parent


class Greenhouse:
    def __init__(self):
        with np.load(HERE / "package/greenhouse-stations.npz") as f:
            self.x = f["stationX"]
            self.t = f["phase"]
            p = f["sections"]
            rails = f["partingStations"]
        self.fields = [
            RectBivariateSpline(
                self.x,
                np.r_[-self.t[:0:-1], self.t],
                np.c_[(-1 if i == 0 else 1) * p[:, :0:-1, i], p[:, :, i]],
                kx=3,
                ky=3,
            )
            for i in range(2)
        ]
        self.parting = PchipInterpolator(rails[:, 0], rails[:, 1:], axis=0)

    def section(self, x, t):
        return np.array(
            [
                float(np.clip(x, self.x[0], self.x[-1])),
                self.fields[0].ev(x, t),
                self.fields[1].ev(x, t),
            ]
        )

    def normal(self, x, t):
        d = 0.0003
        ax = self.section(x + d, t) - self.section(x - d, t)
        across = self.section(x, min(1, t + d)) - self.section(x, max(-1, t - d))
        n = np.cross(ax, across)
        return n / max(0.0000001, np.linalg.norm(n))

    def bridge(self, x, t):
        """Route the central rows onto the exact width of the roof intake bearing."""
        strength = ease((x + 0.145) / 0.095) * (1 - ease((x - 0.555) / 0.13))
        if strength == 0:
            return t
        cut = brentq(lambda v: self.section(x, v)[1] - 0.128, 0, 1)
        rail = 0.230
        k = rail**2 * (1 - cut**2) / (cut**2 * (1 - rail**2))
        routed = t / np.sqrt(k + (1 - k) * t * t)
        return t + strength * (routed - t)

    def blank(self):
        # Rows follow the shutlines of the real panels. Adjacent parts get their
        # mating edges from these same coordinates while retaining independent skins.
        half = np.array(
            [
                0,
                0.048,
                0.098,
                0.155,
                0.204,
                0.230,
                0.25,
                0.286,
                0.337,
                0.39,
                0.435,
                0.468,
                0.486,
                0.500,
                0.516,
                0.538,
                0.571,
                0.625,
                0.705,
                0.78,
                0.854,
                0.908,
                0.948,
                0.971,
                0.985,
                0.995,
                1.0,
            ]
        )
        ts = np.r_[-half[:0:-1], half]
        X0, X1 = self.x[[0, -1]]
        front = self.parting(abs(ts))
        screen0, header, post, door = front.T
        base = np.full(len(ts), X0)

        def full(v):
            return np.full(len(ts), v)

        width = np.abs(ts)
        roof = 1 - ease((width - 0.230) / 0.135)
        start = roof * (-0.033 + 0.035 * np.minimum(1, width / 0.230) ** 3) + (
            1 - roof
        ) * np.maximum(0.14, door + 0.075)
        end = roof * 0.555 + (1 - roof) * 0.625
        sections = [("scuttle", base)]

        def band(name, lower, upper, values):
            for t in values:
                sections.append((name, (1.0 - t) * lower + t * upper))

        band(
            "scuttle", base, screen0, [0.026, 0.095, 0.25, 0.46, 0.68, 0.87, 0.972, 1.0]
        )
        band(
            "screen",
            screen0,
            header,
            [
                0.008,
                0.025,
                0.085,
                0.18,
                0.30,
                0.44,
                0.58,
                0.71,
                0.82,
                0.91,
                0.966,
                0.99,
                1.0,
            ],
        )
        band("post", header, post, [0.09, 0.50, 0.91, 1.0])
        band(
            "door",
            post,
            door,
            [0.015, 0.05, 0.145, 0.27, 0.43, 0.60, 0.75, 0.875, 0.956, 0.987, 1.0],
        )
        band("roof", door, start, [0.08, 0.24, 0.51, 0.73, 0.91, 0.982, 1.0])
        band(
            "duct",
            start,
            end,
            [
                0.013,
                0.042,
                0.12,
                0.23,
                0.36,
                0.50,
                0.645,
                0.785,
                0.90,
                0.966,
                0.989,
                1.0,
            ],
        )
        band(
            "rear deck",
            end,
            full(X1),
            [
                0.006,
                0.018,
                0.05,
                0.10,
                0.16,
                0.22,
                0.29,
                0.36,
                0.43,
                0.50,
                0.57,
                0.64,
                0.71,
                0.78,
                0.84,
                0.89,
                0.93,
                0.966,
                0.988,
                1.0,
            ],
        )
        pts = []
        norm = []
        for _, row in sections:
            for x, t in zip(row, ts):
                phase = self.bridge(x, t)
                pts.append(self.section(x, phase))
                norm.append(self.normal(x, phase))
        parts = defaultdict(list)
        n = len(ts)
        for i, (bandname, row) in enumerate(sections[1:]):
            for j in range(n - 1):
                s = (ts[j] + ts[j + 1]) / 2
                u = abs(s)
                side = "R" if s > 0 else "L"
                if bandname == "duct" and u < 0.230:
                    continue
                name = "Carbon roof hoop and engine coaming"
                if bandname == "screen" and u < 0.985:
                    name = "Laminated windscreen"
                elif bandname == "door" and 0.50 < u < 0.985:
                    name = side + " | door glazing"
                elif bandname in ("door", "roof") and u > 0.337:
                    name = side + " | gullwing outer shell"
                glass = name == "Laminated windscreen" or "door glazing" in name
                edge_zone = (
                    (i == 8 or i == 20 or u > 0.971)
                    if name == "Laminated windscreen"
                    else (u < 0.517 or u > 0.971 or i == 25 or i == 35)
                )
                k = i * n + j
                parts[name].append(
                    ([k, k + n, k + n + 1, k + 1], 1 if glass and edge_zone else 0)
                )
        return np.asarray(pts), np.asarray(norm), parts

    def make(self, old):
        collection = old.users_collection[0]
        carbon = material("Glazed carbon coachwork", (0.029, 0.037, 0.053), 0.32, 0.195)
        screen = material(
            "Laminated smoke glass", (0.27, 0.39, 0.50), 0.05, 0.085, 0.94
        )
        frit = material("Black ceramic glass border", (0.011, 0.017, 0.026), 0.19, 0.18)
        seal = material("Cabin aperture seal", (0.016, 0.020, 0.024), 0.02, 0.41)
        p, n, parts = self.blank()
        for name, patch in parts.items():
            glass = name == "Laminated windscreen" or "door glazing" in name
            material_slots = [screen, frit, seal] if glass else [carbon, carbon, seal]
            vertices = sorted({i for face, _ in patch for i in face})
            local = {v: i for i, v in enumerate(vertices)}
            v = p[vertices].copy()
            no = n[vertices]
            incidence = defaultdict(list)
            faces = []
            slots = []
            for face, slot in patch:
                f = [local[i] for i in face]
                faces.append(f)
                slots.append(slot)
                for a, b in zip(f, f[1:] + f[:1]):
                    incidence[tuple(sorted((a, b)))].append((a, b))
            edge = [edge[0] for edge in incidence.values() if len(edge) == 1]
            # Tangential inset on each own frame provides a real reveal. Both
            # glass interfaces derive from the same optical surface and normal.
            offset = np.zeros_like(v)
            for a, b in edge:
                tangent = v[b] - v[a]
                tangent /= max(1.0e-9, np.linalg.norm(tangent))
                inward = np.cross((no[a] + no[b]) / 2, tangent)
                offset[a] += inward
                offset[b] += inward
            size = np.linalg.norm(offset, axis=1)
            use = size > 1.0e-8
            v[use] += offset[use] / size[use, None] * (0.0007 if glass else 0.00045)
            if glass:
                v -= 0.00035 * no
            gauge = 0.0039 if glass else 0.0052
            k = len(v)
            surface_count = len(faces)
            for f in faces[:surface_count]:
                faces.append([k + i for i in f[::-1]])
            slots.extend(slots[:surface_count])
            for a, b in edge:
                faces.append([a, b, b + k, a + k])
                slots.append(2)
            level = 2 if glass else 1
            obj = new_part(
                name,
                np.vstack((v, v - gauge * no)),
                faces,
                material_slots,
                collection,
                slots,
                level,
            )
            obj["Role"] = "Laminated panel" if glass else "Structural cabin panel"
        bpy.data.objects.remove(old, do_unlink=True)
        return collection


def install(old):
    return Greenhouse().make(old)
