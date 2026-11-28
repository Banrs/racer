"""Lay up the double Venturi, its pierced bellmouth and the folded outwash flanges as one shell."""

from pathlib import Path
import json

import bpy
import numpy as np
from mathutils import Vector
from scipy.interpolate import PchipInterpolator
from wheel_forms import ease, laminate_faces, new_quad_skin

HERE = Path(__file__).resolve().parent


def rails():
    data = json.loads((HERE / "floor-flange.json").read_text())
    inner = np.asarray(data["inboardBendMetres"])
    outer = np.asarray(data["outerFootMetres"])
    inner = np.vstack(
        ([-0.86, 0.742, 0.074], [-0.78, 0.796, 0.089], inner, [0.157, 1.009, 0.092])
    )
    outer = np.vstack(
        ([-0.86, 0.746, 0.073], [-0.78, 0.805, 0.084], outer, [0.157, 1.023, 0.103])
    )
    return [PchipInterpolator(r[:, 0], r[:, 1:], axis=0) for r in (inner, outer)]


def form_diffuser_roll(mid):
    center = mid.shape[1] // 2
    station = mid[:, center, 0]
    # Widen the inner tangent course as the throat becomes the diffuser ramp.
    # Keep the crest and centre courses at their existing heights and breadths.
    roll_course = 3
    advance = ease((station - 1.275) / 0.370)
    release = ease((station - 1.710) / 0.290)
    widening = 0.035 * advance * (1 - release)
    mid[:, center - roll_course, 1] -= widening
    mid[:, center + roll_course, 1] += widening


def make(floor):
    with np.load(HERE / "package/venturi-sections.npz") as data:
        mid = data["midsurface"]
        half_gauge = data["gaugeVector"]
        bleeds = data["bleeds"]
    form_diffuser_roll(mid)
    ni, nj = mid.shape[:2]
    root, foot = rails()
    flange = {}
    centre = nj // 2
    for i, row in enumerate(mid):
        x = row[centre, 0]
        if not -0.90 < x < 0.23:
            continue
        x_eval = np.clip(x, root.x[0], root.x[-1])
        edge_y, edge_z = root(x_eval)
        width, height = foot(x_eval)
        weight = ease((x + 0.90) / 0.12) * ease((0.23 - x) / 0.11)
        active = -0.78 - 1e-5 <= x <= -0.292
        if active:
            flange[i] = max(0.0025, width - edge_y), height - edge_z
        for sign, j in ((-1, 0), (1, nj - 1)):
            original = mid[i, j].copy()
            outer_breadth = abs(original[1])
            desired = np.array(
                [
                    x,
                    sign
                    * (
                        edge_y
                        - (0.0035 * ease((x + 0.84) / 0.06) * ease((-0.232 - x) / 0.06))
                    ),
                    edge_z,
                ]
            )
            change = weight * (desired - original)
            for k in range(centre) if sign < 0 else range(centre + 1, nj):
                b = abs(row[k, 1])
                f = np.clip((b - 0.714) / max(0.025, outer_breadth - 0.714), 0.0, 1.0)
                mid[i, k] += change * ease(f)
    # One indexed surface supplies both load-bearing skins and the walls of the
    # four real slots in the diffuser. The wall opens only where a flange attaches.
    coords = np.vstack(
        ((mid + half_gauge).reshape(-1, 3), (mid - half_gauge).reshape(-1, 3))
    ).tolist()
    faces = []

    def idx(i, j, k):
        return k * ni * nj + i * nj + j

    omitted = {(int(i), j) for i, lo, hi in bleeds for j in range(int(lo), int(hi))}
    for i in range(ni - 1):
        for j in range(nj - 1):
            if (i, j) in omitted:
                continue
            for layer in (0, 1):
                faces.append(
                    (
                        idx(i, j, layer),
                        idx(i + 1, j, layer),
                        idx(i + 1, j + 1, layer),
                        idx(i, j + 1, layer),
                    )
                )
        for j in (0, nj - 1):
            if i in flange and i + 1 in flange:
                continue
            faces.append(
                (idx(i, j, 0), idx(i + 1, j, 0), idx(i + 1, j, 1), idx(i, j, 1))
            )
    for i in (0, ni - 1):
        for j in range(nj - 1):
            faces.append(
                (idx(i, j, 0), idx(i, j + 1, 0), idx(i, j + 1, 1), idx(i, j, 1))
            )
    for i, lo, hi in bleeds:
        loop = [(i, j) for j in range(lo, hi + 1)] + [
            (i + 1, j) for j in range(hi, lo - 1, -1)
        ]
        for (a, b), (c, d) in zip(loop, loop[1:] + loop[:1]):
            faces.append((idx(a, b, 0), idx(c, d, 0), idx(c, d, 1), idx(a, b, 1)))
    for sign, j in ((-1, 0), (1, nj - 1)):
        rings = []
        for i, (breadth, rise) in flange.items():
            x, y, z = mid[i, j]
            travel = np.array([breadth, rise])
            length = np.linalg.norm(travel)
            along = travel / max(length, 1e-7)
            tangent = np.array([1.0, 0.0])
            land = 0.0035
            rounding = min(0.0040, 0.12 * length)
            toe = min(0.0020, 0.07 * length)
            # A short radius leads to a ruled carbon face. The tip has its own
            # rolled thickness, with no step or extra outline laid over the floor.
            crest = np.array([land, 0.0])
            end = crest + travel
            profile = np.vstack(
                (
                    [0.0, 0.0],
                    crest - 0.45 * land * tangent,
                    crest,
                    crest + rounding * along,
                    crest + 0.23 * travel,
                    crest + 0.75 * travel,
                    end - toe * along,
                    end - 0.35 * toe * along,
                    end,
                )
            )
            dirs = np.gradient(profile, axis=0)
            norm = np.stack((-dirs[:, 1], dirs[:, 0]), axis=1)
            norm /= np.linalg.norm(norm, axis=1)[:, None]
            gauge = np.array(
                [
                    0.0033,
                    0.0029,
                    0.0022,
                    0.0016,
                    0.00145,
                    0.00145,
                    0.0014,
                    0.0012,
                    0.00095,
                ]
            )
            ring = []
            for k in (0, 1):
                ids = [idx(i, j, k)]
                for point in (profile + (-1 if k else 1) * gauge[:, None] * norm)[1:]:
                    ids.append(len(coords))
                    coords.append([x, y + sign * point[0], z + point[1]])
                ring.append(ids)
            rings.append(ring)
        for a, b in zip(rings, rings[1:]):
            for k in (0, 1):
                for n in range(len(a[k]) - 1):
                    faces.append((a[k][n], b[k][n], b[k][n + 1], a[k][n + 1]))
            faces.append((a[0][-1], b[0][-1], b[1][-1], a[1][-1]))
        for ring in (rings[0], rings[-1]):
            for n in range(len(ring[0]) - 1):
                faces.append((ring[0][n], ring[0][n + 1], ring[1][n + 1], ring[1][n]))
    new_quad_skin(
        floor, coords, faces, "Continuous double Venturi and formed carbon flanges"
    )


def floor_height(floor, x, y):
    for inset in (0.0, 0.002, 0.005, 0.012, 0.022, 0.035):
        start = Vector((x, float(y - np.sign(y) * inset), 0.51))
        hit, p, _, _ = floor.ray_cast(start, Vector((0.0, 0.0, -1.0)), distance=0.52)
        if hit:
            return p.z
    raise ValueError(f"Missing floor surface at {x:.4f}, {y:.4f}")


def seats(floor, objects):
    bpy.context.view_layer.update()
    surface = floor.evaluated_get(bpy.context.evaluated_depsgraph_get())
    for obj in objects:
        if "floor outer edge strake" in obj.name:
            sign = -1.0 if obj.name.startswith("L") else 1.0
            stations = [
                (-0.270, 0.969, 0.975, 0.0015),
                (-0.265, 0.968, 0.977, 0.0020),
                (-0.242, 0.969, 0.984, 0.0030),
                (-0.205, 0.970, 0.990, 0.005),
                (-0.123, 0.976, 1.002, 0.008),
                (-0.040, 0.982, 1.012, 0.010),
                (0.042, 0.988, 1.019, 0.012),
                (0.19, 0.987, 1.030, 0.016),
                (0.49, 0.991, 1.033, 0.017),
                (0.78, 0.989, 1.033, 0.016),
                (1.0, 0.982, 1.028, 0.013),
                (1.13, 0.976, 1.022, 0.008),
            ]
            rings = []
            for x, y0, y1, h in stations:
                z = floor_height(surface, x, sign * y0) - 0.0012
                f = np.array([0, 0.12, 0.64, 0.91, 0.986, 1.0])
                height = z + h * (0.18 * f + 0.82 * f * f)
                y = y0 + (y1 - y0) * f
                width = np.array([0.0013, 0.0018, 0.0019, 0.0017, 0.0013, 0.0008])
                top = np.c_[np.full(len(y), x), sign * y, height + width]
                bot = np.c_[np.full(len(y), x), sign * y, height - width]
                rings.append(np.vstack((top, bot[::-1])))
            new_quad_skin(
                obj,
                rings,
                laminate_faces(len(rings), len(rings[0])),
                "Side floor strake · paired skin",
            )

    for obj in objects:
        if "swept inlet turning wall" not in obj.name:
            continue
        # Move the bottom of each generator by its own measured seat travel.
        # Transport that travel up the vane while preserving separation of the
        # first two courses and the foil's actual thickness.
        p = np.array([v.co[:] for v in obj.data.vertices])
        rows = p.reshape(-1, 16, 3)
        root = rows[0].copy()
        foot = np.array([floor_height(surface, x, y) - 0.0024 for x, y, _ in root])
        travel = foot - root[:, 2]
        span = rows[:, :, 2] - root[None, :, 2]
        rows[:, :, 2] += travel[None, :] * (1 - ease(np.maximum(0, span) / 0.155))
        obj.data.vertices.foreach_set("co", np.asarray(p, dtype="f4").ravel())
        obj.data.update()
        shoe = next(
            s
            for s in objects
            if s.name
            == obj.name.replace("swept inlet turning wall", "inlet lower shoe")
        )
        # The carbon bearing is a thin pad directly beneath the vane foot.
        # Its footprint follows the actual foil, including the leading radius.
        q = root[:, :2]
        direction = np.roll(q, -1, axis=0) - np.roll(q, 1, axis=0)
        normal = np.c_[direction[:, 1], -direction[:, 0]]
        area = np.sum(q[:, 0] * np.roll(q[:, 1], -1) - q[:, 1] * np.roll(q[:, 0], -1))
        normal *= (
            np.sign(area) / np.maximum(1.0e-8, np.linalg.norm(normal, axis=1))[:, None]
        )
        footprint = q + 0.0023 * normal
        h = np.array([floor_height(surface, x, y) for x, y in footprint])
        rings = [
            np.c_[footprint + offset * normal, h - gauge]
            for gauge, offset in (
                (0.0055, -0.0005),
                (0.0048, 0.0),
                (0.0022, 0.0),
                (0.0016, -0.0005),
            )
        ]
        new_quad_skin(
            shoe,
            rings,
            laminate_faces(len(rings), len(root)),
            "Seat for swept carbon vane",
        )
