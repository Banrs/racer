"""Form the screen, gullwing doors, roof hoop and engine coaming on one transverse mould."""

from collections import defaultdict
import json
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

    def door_rails(self, ts, post, door):
        """Rear shutline of the door and rear edge of its glass, by column.

        Both were placed on this surface from the side photograph (cockpit-features.json):
        the shutline is vertical in that view from the beltline to the roof, and the
        glass ends ahead of it on a swept edge.
        """
        found = json.loads((HERE / "cockpit-features.json").read_text())

        def by_phase(name):
            line = np.asarray(found[name]["stationAndPhase"])
            order = np.argsort(line[:, 1])
            return line[order, 1], line[order, 0]

        def station(curve, t):
            x = np.interp(abs(t), *curve)
            for _ in range(8):  # the column's phase depends on the station it lands on
                x = np.interp(abs(self.bridge(x, t)), *curve)
            return x

        shut, edge = by_phase("doorShutline"), by_phase("glassRearEdge")
        width = np.abs(ts)
        line = np.array([station(shut, t) for t in ts])
        new_door = door + ease((width - 0.20) / 0.10) * (line - door)
        swept = np.minimum(np.array([station(edge, t) for t in ts]), new_door - 0.03)
        inner = post + 0.70 * (new_door - post)
        return new_door, inner + ease((width - 0.47) / 0.06) * (swept - inner)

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
        door, glass = self.door_rails(ts, post, door)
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
            glass,
            [0.015, 0.05, 0.145, 0.27, 0.43, 0.60, 0.75, 0.875, 0.956, 0.987, 1.0],
        )
        # The carbon of the door between the glass and its rear shutline.
        band("door panel", glass, door, [0.2, 0.5, 0.8, 1.0])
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
                elif bandname in ("door", "door panel") and u > 0.337:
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
        self.details(collection, carbon, seal)
        return collection

    def frame(self, x, t):
        """Point, outward unit normal and the two parameter tangents on the left side."""
        d = 2e-4
        p = self.section(x, t)
        sx = (self.section(x + d, t) - self.section(x - d, t)) / (2 * d)
        st = (self.section(x, t + d) - self.section(x, t - d)) / (2 * d)
        n = np.cross(sx, st)
        n /= np.linalg.norm(n)
        return p, (n if n[2] > 0 else -n), sx, st

    def on_surface(self, centre, offsets):
        """Surface points at tangent-plane offsets (metres along X, metres across) from a point."""
        x, t = centre
        p, n, sx, st = self.frame(x, t)
        across = np.cross(n, sx / np.linalg.norm(sx))
        targets = np.outer(offsets[:, 0], sx / np.linalg.norm(sx)) + np.outer(offsets[:, 1], across)
        steps = np.linalg.lstsq(np.column_stack((sx, st)), targets.T, rcond=None)[0].T
        points = np.array([self.frame(x + a, t + b)[:2] for a, b in steps])
        return points[:, 0], points[:, 1]

    def details(self, collection, carbon, seal):
        """The fuel filler flap and the recessed door handle behind each side window."""
        found = json.loads((HERE / "cockpit-features.json").read_text())
        dark = material("Handle recess", (0.012, 0.014, 0.018), 0.1, 0.5)
        # Fuel flap: a flush round lid outlined by its gap.
        flap = found["fuelFlap"]
        radii = np.array([0.0, 0.3, 0.6, 0.85, 0.975, 1.0, 1.03]) * flap["radiusM"]
        angles = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        rings = [np.column_stack((r * np.cos(angles), r * np.sin(angles))) for r in radii[1:]]
        p0, n0 = self.on_surface(flap["stationAndPhase"], np.zeros((1, 2)))
        vertices, flap_normals, faces, slots = [p0[0] + 0.0006 * n0[0]], [n0[0]], [], []
        for k, ring in enumerate(rings):
            p, n = self.on_surface(flap["stationAndPhase"], ring)
            vertices.extend(p + (0.0002 if k >= 4 else 0.0006) * n)
            flap_normals.extend(n)  # the lid reflects as part of the surface it closes
        count = len(angles)
        for i in range(count):
            faces.append([0, 1 + i, 1 + (i + 1) % count])
            slots.append(0)
        for k in range(len(rings) - 1):
            a, b = 1 + k * count, 1 + (k + 1) * count
            for i in range(count):
                j = (i + 1) % count
                faces.append([a + i, b + i, b + j, a + j])
                slots.append(1 if k >= 4 else 0)
        # Handle: a crisp-rimmed pocket behind a cut through the panels. Its wall drops
        # steeply inside the rim and its floor deepens toward the rear, where the hand goes.
        outline = np.asarray(found["handlePocket"]["stationAndPhase"])
        centre = outline.mean(0)
        deep = (outline[:, 0] - outline[:, 0].min()) / np.ptp(outline[:, 0])
        depth = found["handlePocket"]["depthM"] * (0.35 + 0.65 * deep)
        _, normal, _, _ = self.frame(*centre)
        m = len(outline)
        pocket, pocket_faces = [], []
        # (scale of the outline, share of the local depth): a hidden flange, the rim, the wall, the floor.
        profile = ((1.03, -0.03), (1.0, 0.0), (0.965, 0.55), (0.90, 0.86), (0.70, 0.98), (0.35, 1.0))
        for scale, share in profile:
            for (x, t), d in zip(centre + scale * (outline - centre), depth):
                pocket.append(self.frame(x, t)[0] - (0.0008 if share < 0 else share * d) * normal)
        for k in range(len(profile) - 1):
            for i in range(m):
                j = (i + 1) % m
                pocket_faces.append([k * m + i, (k + 1) * m + i, (k + 1) * m + j, k * m + j])
        floor = len(pocket)
        pocket.append(self.frame(*centre)[0] - depth.mean() * normal)
        pocket_faces.extend([(len(profile) - 1) * m + i, floor, (len(profile) - 1) * m + (i + 1) % m] for i in range(m))
        # The cutting die for the panels: the outline swept through the skin.
        rim = np.array([self.frame(x, t)[0] for x, t in outline])
        die = np.vstack((rim + 0.02 * normal, rim - 0.035 * normal))
        die_faces = [[i, (i + 1) % m, m + (i + 1) % m, m + i] for i in range(m)] + [list(range(m))[::-1], list(range(m, 2 * m))]
        tools = bpy.data.collections.new("Handle recess dies")
        for hand, side in ((-1.0, "L"), (1.0, "R")):  # built on the right, mirrored to the left
            flip = np.array([1.0, hand, 1.0])
            lid = new_part(side + " | fuel filler flap", np.asarray(vertices) * flip, faces, [carbon, seal], collection, slots, 0)
            lid.data.normals_split_custom_set_from_vertices((np.asarray(flap_normals) * flip).tolist())
            recess = new_part(side + " | door handle recess", np.asarray(pocket) * flip, pocket_faces, [dark], collection, None, 0)
            # A crisp rim where the panel breaks into the pocket.
            sharp = recess.data.attributes.new("sharp_edge", "BOOLEAN", "EDGE")
            sharp.data.foreach_set("value", [all(m <= v < 2 * m for v in e.vertices) for e in recess.data.edges])
            cutter = new_part(side + " | handle recess die", die * flip, die_faces, [carbon], tools, None, 0)
            cutter.use_fake_user = True
            # Flat walls keep the cut's rim crisp: the skin beside it must not shade into the wall.
            cutter.data.polygons.foreach_set("use_smooth", np.zeros(len(cutter.data.polygons), bool))
            for name in (side + " | gullwing outer shell", "Carbon roof hoop and engine coaming"):
                panel = bpy.data.objects[name]
                cut = panel.modifiers.new("Handle recess", "BOOLEAN")
                cut.operation, cut.solver, cut.object = "DIFFERENCE", "EXACT", cutter
                if "Handle recess faces" not in panel.modifiers:
                    # The cut leaves large many-sided faces; split them so they shade evenly.
                    split = panel.modifiers.new("Handle recess faces", "TRIANGULATE")
                    split.min_vertices = 5


def install(old):
    return Greenhouse().make(old)
