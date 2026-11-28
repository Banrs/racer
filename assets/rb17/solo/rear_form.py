"""Form the rear clamshell, its relief slot and the concentric wheel return in one grid."""

import json
from pathlib import Path
import numpy as np
from scipy.interpolate import (
    BSpline,
    CubicSpline,
    PchipInterpolator,
    make_interp_spline,
    make_lsq_spline,
)
from panel_work import Panel, edit, stations
from wheel_forms import WheelOpening, WheelShoulder, ease
from clamshell_die import Clamshell
import sidepod_press as press


FLANK_STATIONS = np.r_[0.0, np.linspace(0.07, 1.0, 12)]
# Order of the intermediate controls runs outward from the slot to the roll.
FLANK_CONTROLS = np.array([0.05, 0.34, 0.67, 0.94, 1.02, 0.96, 1.16])


def flank_section(stock, cut, tool):
    angles = cut + FLANK_STATIONS * (np.pi / 2 - cut)
    section = make_interp_spline(FLANK_STATIONS, [stock.point(a) for a in angles])
    # The end triples retain the position and end derivatives of the nominal
    # section where it meets the lower slot lip and the circular arch roll.
    section.c[3:-3, 1:] -= np.outer(FLANK_CONTROLS, tool)
    return section(FLANK_STATIONS[1:-1])


def leading_hem(section, station, bearing):
    """Seat the low painted wheel return on its measured front bearing."""
    (z0, y0), (z1, y1) = bearing["heightAndHalfBreadthM"]
    foot = section[20]
    top_z = section[15, 2]
    seat = ease((station - press.AFT) / (bearing["foreSeatXMetres"] - press.AFT))
    seat *= 1 - ease(
        (station - bearing["aftSeatXMetres"]) / (1.335 - bearing["aftSeatXMetres"])
    )
    y = y0 + (foot[2] - z0) * (y1 - y0) / (z1 - z0)
    # The delta at the bearing is carried through the adjoining section with
    # zero end slope and curvature. The upper rollover keeps its own form.
    deltay = seat * (y - foot[1])
    depth = (top_z - section[15:21, 2]) / max(0.001, top_z - foot[2])
    section[15:21, 1] += deltay * ease(depth)
    # The first lip course and the return lie inside the painted foot. Carry
    # the fold of the wheel mould through the end of the incoming tunnel.
    for j, inset in enumerate((0.002, 0.005, 0.016), 21):
        section[j, 1] += seat * (foot[1] - inset - section[j, 1])


def leading_flank(row, breadth, roll, shoulder_z):
    """Meridian from the slot to the rolled opening through one formed shoulder."""
    start, foot = row[6], row[20]
    radial = start - foot
    radial[1] = 0
    height = radial[2]
    radial /= np.linalg.norm(radial)
    # Locate the shoulder by elevation within the oblique transverse frame.
    fraction = np.clip((start[2] - shoulder_z) / max(0.001, height), 0.06, 0.89)
    edge = start + fraction * (foot - start)
    edge[1] = max(breadth, start[1] + 0.002, foot[1] + roll)
    down = -radial
    out = np.array([0.0, 1.0, 0.0])
    # The section below the shoulder has a single draw angle, turning around
    # the existing arch hem where the wheel cuts through the side face.
    centre = foot + roll * radial
    delta = edge - centre

    def hem(f):
        return centre + roll * (np.cos(f) * out + np.sin(f) * radial)

    # The outer tangent on the forward side of the hem meets the flat wall.
    angle = np.arctan2(np.dot(delta, radial), delta[1]) - np.arccos(
        np.clip(roll / np.linalg.norm(delta), -1, 1)
    )
    end = hem(angle)
    lower = end - edge
    upper = edge - start
    # A gently convex crown before the shoulder, with its end tangent still
    # pointing outwards. A short tool radius joins it to the lower draw.
    top_mid = start + 0.63 * upper
    top_mid += 0.17 * np.dot(upper, down) * radial
    u = np.array([0.13, 0.36, 0.61, 0.85, 0.975])[:, None]
    top = (1 - u)**2 * start + 2 * u * (1 - u) * top_mid + u**2 * edge
    bottom = edge + np.array([0.035, 0.20, 0.46, 0.72, 1.0])[:, None] * lower
    brim = [hem(angle + f * (-np.pi / 2 - angle)) for f in (0.3, 0.72)]
    shoulder = np.vstack((top, edge, bottom, brim))

    # At the wheel the circular opening cuts the shoulder off. Fair the
    # transverse sections at common elevations: blending course numbers
    # would turn the horizontal break up the oblique side of the arch.
    weight = ease((shoulder_z - foot[2] - 0.018) / 0.20)
    if weight >= 1:
        return shoulder
    phi = 0.0
    lip_drop = max(0.0, (row[4, 2] - row[5, 2]) / max(0.001, row[5, 1] - row[4, 1]))
    for _ in range(4):
        seat = hem(phi)
        maximum = max(breadth, start[1], seat[1])
        control_y = maximum + np.sqrt((maximum - start[1]) * (maximum - seat[1]))
        depth = np.dot(start - seat, radial)
        drop = min(0.5 * depth, lip_drop * (control_y - start[1]))
        phi = np.arctan2(seat[1] - control_y, depth - drop)
    control = start - drop * radial
    control[1] = control_y
    def fair(u):
        return (1 - u)**2 * start + 2 * u * (1 - u) * control + u**2 * seat

    upper = fair(np.linspace(0, 1, 97)[:, None])
    hem_points = [hem(phi + f * (-np.pi / 2 - phi)) for f in (0.2, 0.65)]
    normal = np.vstack((fair(np.linspace(0, 1, 12)[1:, None]), hem_points))
    # Sample both meridians where their actual faces cross the same level.
    reference = np.vstack((upper, hem_points, foot))[::-1]
    creased = np.vstack((start, shoulder, foot))[::-1]
    levels = weight * shoulder[:, 2] + (1 - weight) * normal[:, 2]
    result = np.empty_like(shoulder)
    for j in range(3):
        smooth = np.interp(levels, reference[:, 2], reference[:, j])
        sharp = np.interp(levels, creased[:, 2], creased[:, j])
        result[:, j] = smooth + weight * (sharp - smooth)
    return result


def partition_jamb(row, y, spacing):
    """Place the slot courses on the same smooth jamb section as the rear arch."""
    top = row[: np.argmax(row[:21, 1]) + 1]
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(row[:21], axis=0), axis=1))]
    upper, lower = np.interp([y, y + spacing], top[:, 1], length[: len(top)])
    inner = upper * np.array([0.0, 0.35, 0.64, 0.87, 0.974, 1.0])
    outer = np.linspace(lower, length[20], 15)
    row[:21] = np.column_stack(
        [
            np.interp(np.r_[inner, outer], length, coordinates)
            for coordinates in row[:21].T
        ]
    )
    return row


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
    drawings = json.loads(Path(__file__).with_name("rear-press.json").read_text())
    observation = np.array(drawings["stationsXZandBreadth"])
    plan = np.array(drawings["planShoulderEdgeMetres"])
    flank = drawings["outerFlankTool"]
    flank_tool = BSpline(flank["knotsMetres"], flank["controlMovementsMetres"], 3)
    slot_y = PchipInterpolator(*plan.T)
    t0, t1 = observation[[0, -1], 0]
    shots = CubicSpline(
        observation[:, 0], observation[:, 1:], axis=0, bc_type="natural"
    )
    dense = stations(x)
    # Keep the common rear transverse frame of the removable upper clamshell.
    bearing = np.argmin(abs(dense - press.AFT))
    dense[bearing] = press.AFT
    datum_y = 0.775
    # Longitudinal crown elevation is a single cubic rail independent of the
    # S-shaped slot in plan. The silver side exposure fixes the open lip height.
    samples = np.linspace(t0, t1, 39)
    levels = []
    for q in samples:
        y = float(slot_y(q))
        _, _, low_z = shots(q)
        level = low_z + die.height(q, datum_y) - die.height(q, y)
        on_arch = ease((q - 1.23) / 0.15)
        if on_arch:
            rim = blend(q)[20]
            rim[[0, 2]] = axle.circular(azimuth(q))
            side = WheelShoulder.lateral(
                datum_y, rim[1] + axle.roll, die.rear_breadth(q)
            )
            angle_at_cut = WheelShoulder.angle(y, *side)
            depth = max(0.015, low_z - rim[2])
            power = 1 + 3 * ease((depth - 0.055) / 0.20)
            fraction = 1 - (1 - np.cos(angle_at_cut)) ** power
            level += on_arch * (rim[2] + depth / fraction - level)
        levels.append(level)
    knots = np.r_[[t0] * 4, [1.30, 1.58, 1.81], [t1] * 4]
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
        _, z_top, z_low = shots(r0)
        photo_weight = ease((t - t0 + 0.11) / 0.11) * ease((t1 + 0.11 - t) / 0.11)
        start = a[0].copy()
        ycut = np.clip(
            slot_y(np.clip(t, *plan[[0, -1], 0])),
            start[1] + 0.010,
            die.rear_breadth(t) - 0.003,
        )
        spacing = 0.0018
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
        lower_cut = stock.trimmed_at(ycut + spacing)
        a[6] = stock.point(lower_cut)
        # The upper skin carries a broad offset for the free laminate. Moving
        # the slit changes only its trim lines, never the adjacent shoulder.
        lid = 0.0024 + photo_weight * max(0, z_top - z_low - 0.0024)
        inner = min(start[1], datum_y - 0.045)
        base_z = die.height(t, inner)
        slope = (die.height(t, inner + 0.001) - die.height(t, inner - 0.001)) / 0.002
        for j, f in ((1, 0.35), (2, 0.64), (3, 0.87), (4, 0.974), (5, 1.0)):
            y = start[1] + f * (ycut - start[1])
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
        flank_station = np.clip(t, flank_tool.t[0], flank_tool.t[-1])
        a[7:18] = flank_section(stock, lower_cut, flank_tool(flank_station))
        for j, f in ((18, 0.2), (19, 0.65), (20, 1.0)):
            a[j] = stock.hem(stock.contact + f * (np.pi - stock.contact))
        outer = np.array([0.0, 1.0, 0.0])
        width = max(0.014, rim[1] - base[-1, 1])
        for j, frac in ((21, 0.24), (22, 0.68), (23, 1.0)):
            a[j] = rim - frac * width * outer
        if t < 1.335:
            before_slot = 1 - ease((t - 1.14) / 0.195)
            jamb = die.rear_jamb(t, start, 20, rim)
            if t > press.AFT:
                jamb = partition_jamb(jamb, ycut, spacing)
            # Use the same longitudinal crown rail all the way to the
            # sidepod. The interior mount and the wheel return keep their seats.
            breadth = ease((jamb[:, 1] - start[1]) / max(0.03, ycut - start[1]))
            depth = ease((jamb[:, 2] - rim[2]) / max(0.025, jamb[5, 2] - rim[2]))
            after_dock = ease((t - press.AFT) / 0.18)
            jamb[:, 2] += after_dock * (elevation - stock_height) * breadth * depth
            if press.AFT - 0.00001 <= t < 1.25:
                # The transverse frame at the aft end of the extractor is
                # the forward frame of the wheelhouse. Carry the entire
                # painted wall down to the arch, including its inner return.
                incoming = die.housing_dock(t, start, 20)
                incoming[11:] = press.wheelhouse_frame(t)
                # The lower shoulder remains nearly level to the last
                # observed side section. The wheel mould takes over beyond it.
                reach = ease((t - 1.11) / (1.25 - 1.11))
                jamb = incoming + reach * (jamb - incoming)
            a += before_slot * (jamb - a)
            if t > press.AFT:
                leading_hem(a, t, drawings["forwardWheelOpeningBearing"])
        if press.AFT < t < 1.52:
            # Both trim rails stay on their own seats as the sidepod wall
            # develops into the leading quadrant of the circular wheel arch.
            reach = ease((t - press.AFT) / 0.092)
            shoulder_z = press.seat_section(press.AFT)[1] + 0.026 * (t - press.AFT)
            reach *= ease((1.52 - t) / 0.14)
            if reach:
                flank = leading_flank(a, die.rear_breadth(t), axle.roll, shoulder_z)
                a[7:20] += reach * (flank - a[7:20])
        rows.append((base + retained * (a - base)) * [1, hand, 1])
    n, m = len(rows), len(chart.v)
    cells = {}
    cassette = bm.faces.layers.int.get("Removable cassette stock")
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
                vertex[moulded] = 1
            cells[i, j] = vertex
    chart.connect([r[0] for r in chart.grid], [cells[i, 1] for i in range(n)])
    core = np.flatnonzero((dense >= 1.105) & (dense <= plan[-1, 0]))
    first, last = core[0], core[-1]
    for i in range(n - 1):
        for j in range(1, m - 1):
            if j == 5 and first <= i < last:
                continue
            face = chart.face(
                [cells[i, j], cells[i + 1, j], cells[i + 1, j + 1], cells[i, j + 1]],
                1 if j >= 21 else chart.material,
            )
            if j >= 5 and dense[i + 1] <= press.AFT + 0.00001:
                face[cassette] = 1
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
