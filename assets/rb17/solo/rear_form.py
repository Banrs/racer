"""Form the rear clamshell, its relief slot and the concentric wheel return in one grid."""

import json
from pathlib import Path
import numpy as np
from scipy.interpolate import BSpline, CubicSpline, PchipInterpolator
from panel_work import Panel, edit, stations
from wheel_forms import WheelOpening, ease
from clamshell_die import Clamshell


def form(bm, hand):
    moulded = bm.verts.layers.int["Rear formed section"]
    chart = Panel(bm, hand, 98, 111, 20, 43)
    p = chart.p.copy()
    p[:, :, 1] *= hand
    x = p[:, 4, 0]
    blend = PchipInterpolator(x, p, axis=0)
    axle = WheelOpening("rear")
    die = Clamshell()
    edge = p[:, 20].copy()
    angle = np.degrees(
        np.unwrap(
            np.arctan2(edge[1:-1, 2] - axle.centre[1], edge[1:-1, 0] - axle.centre[0])
        )
    )
    angle = np.where(angle < -100, angle + 360, angle)
    # Unwrap against the forward jamb so the crown is one ordered circular sector.
    angle = np.degrees(np.unwrap(np.radians(angle)))
    angle -= 360 * round((angle[0] - 190) / 360)
    azimuth = PchipInterpolator(x[1:-1], angle)
    observation = np.array(
        json.loads(Path(__file__).with_name("rear-press.json").read_text())[
            "stationsXZandBreadth"
        ]
    )
    t0, t1 = observation[[0, -1], 0]
    shots = CubicSpline(
        observation[:, 0], observation[:, 1:], axis=0, bc_type="natural"
    )
    dense = stations(x)
    # The shell and its return share this press. Only the slot separates the
    # top lip from the lower skin, and its dark face is actual carbon laminate.
    rows = []
    for t in dense:
        a = blend(t)
        base = a.copy()
        retained = ease((t - x[0]) / (x[1] - x[0])) * ease(
            (x[-1] - t) / (x[-1] - x[-2])
        )
        rim = a[20].copy()
        circular = axle.circular(azimuth(np.clip(t, x[1], x[-2])))
        # Ahead of the tyre the jamb follows the sidepod exit. Spinning this
        # part of the panel about the axle pulls the shoulder aft at its join.
        on_wheel = retained * ease((t - 1.105) / 0.205)
        rim[[0, 2]] += on_wheel * (circular - rim[[0, 2]])
        r0 = np.clip(t, t0, t1)
        y_read, z_top, z_low = shots(r0)
        land = a[0, 1] + 0.69 * (rim[1] - a[0, 1])
        photo_weight = ease((t - t0 + 0.11) / 0.11) * ease((t1 + 0.11 - t) / 0.11)
        top = (1.0 - photo_weight) * die.height(t, land) + photo_weight * (
            z_top + (t - r0) * shots(r0, 1)[1]
        )
        ycut = land + photo_weight * (y_read - land)
        ycut = np.clip(ycut, a[0, 1] + 0.024, rim[1] - 0.023)
        gap = (
            ease((t - 1.19) / 0.15)
            * ease((2.09 - t) / 0.10)
            * max(0.003, z_top - z_low - 0.0024)
        )
        start = a[0].copy()
        joint = np.array([t, ycut, top])
        opened = ease((t - 1.15) / 0.14) * ease((2.12 - t) / 0.09)
        spacing = (1 - opened) * 0.022 + opened * 0.002
        low = joint + [0, spacing, -gap - opened * 0.0016]
        direction = low[[0, 2]] - rim[[0, 2]]
        unit = np.array([direction[0], 0, direction[1]]) / max(
            0.0001, np.linalg.norm(direction)
        )
        outer = np.array([0, 1.0, 0])
        radius = axle.roll
        centre_roll = rim + radius * unit
        root = centre_roll + radius * outer
        # The rear wheel lip turns in below the shoulder. Its breadth is
        # independent of the sprung body's widest point seen in plan.
        shoulder_y = float(die.rear_breadth(t))
        dx, dz = root[0] - low[0], root[2] - low[2]
        shoulder = BSpline(
            [0, 0, 0, 0, 0.23, 0.48, 0.75, 1, 1, 1, 1],
            [
                low,
                [t, low[1] + 0.58 * (shoulder_y - low[1]), low[2]],
                [t + 0.04 * dx, shoulder_y - 0.002, low[2] + 0.035 * dz],
                [t + 0.14 * dx, shoulder_y + 0.0015, low[2] + 0.18 * dz],
                [t + 0.44 * dx, shoulder_y + 0.001, low[2] + 0.51 * dz],
                [
                    root[0] - 0.18 * dx,
                    root[1] + 0.35 * (shoulder_y - root[1]),
                    root[2] - 0.19 * dz,
                ],
                root,
            ],
            3,
        )

        def section(f):
            # An ellipse has a vertical tangent at the hem and a transverse
            # tangent at the shoulder. Each adjoining surface uses that tangent.
            theta = f * np.pi / 2
            point = root + np.sin(theta) * (low - root)
            # The lateral travel runs from the outer hem inboard to the slot.
            point[1] = root[1] + (low[1] - root[1]) * (1.0 - np.cos(theta))
            cheek = 1 - ease((t - 1.34) / 0.24)
            return point + cheek * (shoulder(1 - f) - point)

        inner_offset = start[2] - die.height(*start[:2])
        outer_offset = joint[2] - die.height(*joint[:2])
        for j, f in ((1, 0.35), (2, 0.64), (3, 0.87), (4, 0.974), (5, 1.0)):
            a[j] = start + f * (joint - start)
            section_weight = ease(f)
            a[j, 2] = (
                die.height(*a[j, :2])
                + (1 - section_weight) * inner_offset
                + section_weight * outer_offset
            )
        a[6] = low
        for j, f in enumerate(
            (
                0.98,
                0.91,
                0.81,
                0.705,
                0.595,
                0.48,
                0.365,
                0.257,
                0.16,
                0.085,
                0.031,
                0.0,
            ),
            7,
        ):
            a[j] = section(f)
        for j, frac in ((18, 0.20), (19, 0.65), (20, 1.0)):
            phi = frac * np.pi / 2
            a[j] = centre_roll + radius * (np.cos(phi) * outer - np.sin(phi) * unit)
        width = max(0.014, rim[1] - base[-1, 1])
        for j, frac in ((21, 0.24), (22, 0.68), (23, 1.0)):
            a[j] = rim - frac * width * outer
        if t < 1.335:
            before_slot = 1 - ease((t - 1.14) / 0.195)
            jamb = die.rear_jamb(t, start, 20, rim)
            a += before_slot * (jamb - a)
        rows.append((base + retained * (a - base)) * [1, hand, 1])
    n, m = len(rows), len(chart.v)
    cells = {}
    chart.remove_old()
    course = bm.verts.layers.int["CourseV"]
    station = bm.verts.layers.float["Frame station m"]
    for i, row in enumerate(rows):
        for j in range(1, m):
            if i in (0, n - 1):
                vertex = chart.grid[0 if i == 0 else -1][j]
            else:
                vertex = chart.vertex(row[j])
                vertex[course] = int(chart.v[j]) + 1
                vertex[station] = dense[i]
                vertex[moulded] = int(j >= 5)
            cells[i, j] = vertex
    chart.connect([r[0] for r in chart.grid], [cells[i, 1] for i in range(n)])
    core = np.flatnonzero((dense >= 1.31) & (dense <= 2.09))
    first, last = core[0], core[-1]
    for i in range(n - 1):
        for j in range(1, m - 1):
            if j == 5 and first <= i < last:
                continue
            chart.face(
                [cells[i, j], cells[i + 1, j], cells[i + 1, j + 1], cells[i, j + 1]],
                1 if j >= 21 else chart.material,
            )
    path = [(i, 5) for i in range(first, last + 1)] + [
        (i, 6) for i in range(last, first - 1, -1)
    ]
    prev = [cells[k] for k in path]
    for gauge, back, slot in (
        (0.0012, 0.0001, chart.material),
        (0.0029, 0.0017, 1),
        (0.0036, 0.0075, 1),
    ):
        folded = []
        for i, j in path:
            dy = hand * (-1 if j == 5 else 1) * back
            vertex = chart.vertex(rows[i][j] + [0, dy, -gauge])
            vertex[moulded] = 1
            folded.append(vertex)
        for j, v in enumerate(prev):
            k = (j + 1) % len(prev)
            chart.face([v, prev[k], folded[k], folded[j]], slot)
        prev = folded
    chart.clear_unused()


def install(body):
    edit(body, form)
