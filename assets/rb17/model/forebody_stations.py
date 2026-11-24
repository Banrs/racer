"""A common forward overhang package for the physical mould and its tooling.

The release's original machining coordinates are material coordinates. The new
bicubic net supplies the installed coordinates for every panel control point.
Non-body parts under the bonnet follow the longitudinal motion of its fair
master section. Axles, wheels and suspension retain their own datums.
"""
from bisect import bisect_right
from functools import lru_cache
from math import sqrt

import numpy as np
from mathutils import Vector

import coachwork_master as master
from package import PAINTED_NOSE_STATION

# The crest and front lamp were surveyed from separate photographic cameras.
# Span curvature is an editable conic with a finite centreline radius.
CROWN_RADIUS = .78
CONIC_CONSTANT = -2.50
BLEND_START = -2.308
BLEND_END = -1.841


def section_weight(s):
    t = min(1., max(0., (s - BLEND_START) / (BLEND_END - BLEND_START)))
    return (1. - t) ** 2 * (1. + 2. * t)


def new_sweep(y):
    radicand = 1. - (1. + CONIC_CONSTANT) * (y / CROWN_RADIUS) ** 2
    return y*y / (CROWN_RADIUS * (1. + sqrt(radicand)))


def outer_return_shift(x):
    t = min(1., max(0., (x + 1.98) / (BLEND_END + 1.98)))
    return (PAINTED_NOSE_STATION - master.U_MIN) * (1. - t)**2 * (1. + 2.*t)


def control_shifts(s):
    row = master._section(float(s)).reshape(9, 3)
    shift = PAINTED_NOSE_STATION - master.U_MIN
    weight = section_weight(s)
    result = []
    for x, y, z in row:
        centre = weight * (shift + new_sweep(y) - .415 * (y / .90)**2.48)
        t = min(1., max(0., (y - .72) / .13))
        shoulder = t*t*(3. - 2.*t)
        result.append(centre + shoulder * (outer_return_shift(x) - centre))
    return np.array(result)


def make_offsets():
    spans = []
    for s0, s1 in zip(master.STATIONS, master.STATIONS[1:]):
        if s0 >= BLEND_END:
            spans.append(np.zeros((4, 9)))
            continue
        step = 1.e-5
        d0, d1 = control_shifts(s0), control_shifts(s1)
        m0 = (control_shifts(s0 + step) - d0) / step
        m1 = (d1 - control_shifts(s1 - step)) / step
        if s0 == master.U_MIN:
            m0[0] = 0.
        if s1 == BLEND_END:
            m1[:] = 0.
        h = (s1 - s0) / 3.
        spans.append(np.stack((d0, d0 + h*m0, d1 - h*m1, d1)))
    return np.array(spans)


OFFSETS = make_offsets()


@lru_cache(maxsize=8192)
def section(s):
    i = min(len(OFFSETS)-1, max(0, bisect_right(master.STATIONS, s)-1))
    s0, s1 = master.STATIONS[i:i+2]
    t = min(1., max(0., (s - s0) / (s1 - s0)))
    v = 1. - t
    return np.array([v**3, 3*v*v*t, 3*v*t*t, t**3]) @ OFFSETS[i]


def installed_section(s):
    row = master._section(s).reshape(9, 3).copy()
    row[:, 0] += section(s)
    return row


def installed_net():
    data = master.master_net()
    net = np.array(data['controlNet'])
    net[:, :, 0] += np.concatenate([OFFSETS[0]] + [span[1:] for span in OFFSETS[1:]])
    data['controlNet'] = net.tolist()
    data['paintedNoseStationMetres'] = PAINTED_NOSE_STATION
    return data


@lru_cache(maxsize=65536)
def tooling_offset(x, y, z):
    if x >= BLEND_END:
        return 0.
    # The forward aerofoil and lower returns can project in front of the
    # painted coedge. They share the end section's motion. Rearward, each
    # point is installed by evaluating the same 2D parameter on the new die.
    s, v = master.parameters_at(x, y)
    j, basis = master._basis(v)
    roof_shift = float(basis @ section(s)[j:j+4])
    if y <= .68:
        return roof_shift
    skin_height = master.point(s, v).z
    below_skin = skin_height - z
    if below_skin <= .006:
        return roof_shift

    # The forward wheelhouse is returned to the wheel datum below the skin.
    # Its lower wall follows the longitudinal floor section. Across the
    # shoulder the section tangent matches the upper die at the rolled edge.
    lateral = min(1., max(0., (y - .68) / .15))
    depth = min(1., max(0., (below_skin - .006) / .026))
    weight = lateral*lateral*(3. - 2.*lateral) * depth*depth*(3. - 2.*depth)
    floor_shift = outer_return_shift(x)
    return roof_shift + weight * (floor_shift - roof_shift)


def installed_point(point):
    """Position a mould coordinate on the formed forebody section."""
    if point.x >= BLEND_END:
        return point.copy()
    return Vector((point.x + tooling_offset(point.x, abs(point.y), point.z), point.y, point.z))


def install_cages(collections):
    # Operate on editable control meshes before bevels and Catmull–Clark.
    # Multiple mesh users at different locations receive local control nets.
    for coll in collections:
        for ob in coll.all_objects:
            if ob.get('rb17OnInstalledMould'):
                continue
            if ob.type == 'FONT':
                transform = ob.matrix_world.copy()
                at = transform.translation
                offset = tooling_offset(float(at.x), abs(float(at.y)), float(at.z))
                if offset:
                    transform.translation = at + Vector((offset, 0., 0.))
                    ob.matrix_world = transform
                continue
            if ob.type != 'MESH':
                continue
            world = ob.matrix_world
            if min((world @ Vector(p)).x for p in ob.bound_box) >= BLEND_END:
                continue
            if ob.data.users > 1:
                ob.data = ob.data.copy()
            back = world.inverted()
            for vert in ob.data.vertices:
                pos = world @ vert.co
                dx = tooling_offset(float(pos.x), abs(float(pos.y)), float(pos.z))
                if dx:
                    pos.x += dx
                    vert.co = back @ pos
            ob.data.update()
