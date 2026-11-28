"""Form the rear clamshell, its relief slot and the concentric wheel return in one grid."""

import json
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator, make_lsq_spline
from panel_work import Panel, edit, stations
from wheel_forms import WheelOpening, WheelShoulder, ease
from clamshell_die import Clamshell
import sidepod_press as press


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
    datum_y = 0.775
    # Longitudinal crown elevation is a single cubic rail independent of the
    # S-shaped slot in plan. The silver side exposure fixes the open lip height.
    samples = np.linspace(t0, t1, 25)
    levels = []
    for q in samples:
        rim = blend(q)[20]
        rim[[0, 2]] = axle.circular(azimuth(q))
        y, _, low_z = shots(q)
        side = WheelShoulder.lateral(datum_y, rim[1] + axle.roll, die.rear_breadth(q))
        angle_at_cut = WheelShoulder.angle(y, *side)
        depth = max(0.015, low_z - rim[2])
        power = 1 + 3 * ease((depth - 0.055) / 0.20)
        fraction = 1 - (1 - np.cos(angle_at_cut)) ** power
        levels.append(rim[2] + depth / fraction)
    knots = np.r_[[t0] * 4, [1.56, 1.76], [t1] * 4]
    height_rail = make_lsq_spline(samples, levels, knots, k=3)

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
        stock_height = die.height(t, datum_y)
        elevation = stock_height + photo_weight * (
            height_rail(r0) + (t - r0) * height_rail(r0, 1) - stock_height
        )
        power = 1 + 3 * ease((z_low - rim[2] - 0.055) / 0.20)
        stock = WheelShoulder(
            np.array([t, datum_y, elevation]),
            rim,
            die.rear_breadth(t),
            axle.roll,
            power,
        )
        lower_cut = stock.trimmed_at(low[1])
        a[6] = stock.point(lower_cut)
        # The upper skin carries a broad offset for the free laminate. Moving
        # the slit changes only its trim lines, never the adjacent shoulder.
        lid = max(0.0024, z_top - z_low)
        inner = min(start[1], datum_y - 0.045)
        base_z = die.height(t, inner)
        slope = (die.height(t, inner + 0.001) - die.height(t, inner - 0.001)) / 0.002
        for j, f in ((1, 0.35), (2, 0.64), (3, 0.87), (4, 0.974), (5, 1.0)):
            y = start[1] + f * (joint[1] - start[1])
            if y >= datum_y:
                point = stock.point(stock.trimmed_at(y))
            else:
                u = np.clip((y - inner) / (datum_y - inner), 0, 1)
                point = np.array(
                    [
                        t,
                        y,
                        (1 + 2 * u) * (1 - u) ** 2 * base_z
                        + u * u * (3 - 2 * u) * elevation
                        + (datum_y - inner) * slope * u * (1 - u) ** 2,
                    ]
                )
            point[2] += lid * ease((y - inner) / (datum_y - inner))
            a[j] = point
        for j, f in enumerate(np.linspace(0.07, 1, 12), 7):
            a[j] = stock.point(lower_cut + f * (np.pi / 2 - lower_cut))
        for j, f in ((18, 0.2), (19, 0.65), (20, 1.0)):
            a[j] = stock.hem(stock.contact + f * (np.pi - stock.contact))
        outer = np.array([0.0, 1.0, 0.0])
        width = max(0.014, rim[1] - base[-1, 1])
        for j, frac in ((21, 0.24), (22, 0.68), (23, 1.0)):
            a[j] = rim - frac * width * outer
        if t < 1.335:
            before_slot = 1 - ease((t - 1.14) / 0.195)
            jamb = die.rear_jamb(t, start, 20, rim)
            if t < press.AFT:
                web = press._web(t, press._blade_row((t, None, "land"))[0])
                press.mounting_return(jamb, 20, t, web)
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
