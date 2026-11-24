"""Pressed carbon wheel bay. All formers are in the front spindle coordinate system.

Cubic meridians sweep around the spindle. The inner radius leaves the uprights
and wishbones exposed. The crown makes space for the tread, rises into a stiff
rib inside the wheel bay, then rolls back under the fender ejector. The two
faces of the laminate share their end returns.
"""
from math import cos, radians, sin
import bmesh
from mathutils import Vector
from body import Cage
from package import FRONT_AXLE, FRONT_RADIUS

ANGULAR_SPANS = 26
LAMINATE_GAUGE = .002


def meridian(angle):
    c = cos(angle)
    rib = FRONT_RADIUS + .040 + .040*max(0.,c)**2 + .021*min(0.,c)**2
    # y, radius and the tangent handle on each cross-section former. Each
    # incoming handle is the reflection of the outgoing handle at the join.
    knots = [
        ((.602, .232), (.000, .018)),
        ((.602, .291), (.001, .019)),
        ((.624, .345), (.009, .010)),
        ((.687, .359), (.019, .000)),
        ((.789, rib), (.026, .000)),
        ((.881, .355), (.021, -.002)),
        ((.948, .347), (.016, -.002)),
    ]
    pairs = [(Vector(point), Vector(handle)) for point, handle in knots]
    surface, reverse = [], []
    for index, ((a, ha), (d, hd)) in enumerate(zip(pairs, pairs[1:])):
        b, c = a + ha, d - hd
        # The straight inner skirt and outboard flange each use one span.
        if index == 0:
            samples = (0.,)
        elif index == len(pairs) - 2:
            samples = (0., 1.)
        else:
            samples = (0., .5)
        for t in samples:
            s = 1. - t
            point = a*s**3 + b*(3*s*s*t) + c*(3*s*t*t) + d*t**3
            tangent = ((b-a)*s*s + (c-b)*2*s*t + (d-c)*t*t).normalized()
            normal = Vector((-tangent.y, tangent.x))
            surface.append(point)
            reverse.append(point + LAMINATE_GAUGE*normal)
    return surface + list(reversed(reverse))


def make_front_tubs(collection, material):
    for sign, label in ((-1, 'L'), (1, 'R')):
        cage = Cage()
        rings = []
        for index in range(ANGULAR_SPANS + 1):
            angle = radians(-40. + 264.*index/ANGULAR_SPANS)
            c, s = cos(angle), sin(angle)
            rings.append([cage.vertex((FRONT_AXLE + r*c, sign*y, FRONT_RADIUS + r*s))
                          for y, r in meridian(angle)])
        for a, b in zip(rings, rings[1:]):
            for j in range(len(a)):
                k = (j + 1) % len(a)
                cage.quad(a[j], a[k], b[k], b[j])
        for ring in (rings[0], rings[-1]):
            for j in range(len(ring)//2 - 1):
                cage.quad(ring[j], ring[j+1], ring[-j-2], ring[-j-1])
        ob = cage.object(label+' | formed carbon front wheel tub', [material], collection)
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.to_mesh(ob.data)
        bm.free()
        ob.data.update()
        ob['rb17OnInstalledMould'] = True
        ob['rb17WheelClearance'] = True
        ob['rb17WheelTub'] = True
        ob['laminateGaugeMetres'] = LAMINATE_GAUGE
