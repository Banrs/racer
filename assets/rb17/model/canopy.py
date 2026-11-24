"""RB17 cockpit cassette, aero-engine clamshell and two-seat interior.

All dimensions are in metres in the axle-midpoint vehicle frame. First construct
one continuous set of rolled canopy sections. Cut the three bonded panes and the
induction-cover opening out of that surface. The pane laminates, crown, properly
inset exhaust, carbon enclosure and interior trim derive from those boundaries.
"""

import math
from collections import defaultdict
import bpy
from mathutils import Vector
from cockpit_package import canopy_join, interpolation, PLINTH_TIP, PLINTH_SHOULDER, PLINTH_RADIUS_Y, PLINTH_TAPER

PI = math.pi


def smooth(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _material(name, color, rough, metal=0.0, coat=0.0, transmission=0.0, alpha=1.0, glow=0.0):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*color, alpha)
    m.use_nodes = True
    p = m.node_tree.nodes.get("Principled BSDF")
    for name_, value in [
        ("Base Color", (*color, 1.0)),
        ("Roughness", rough),
        ("Metallic", metal),
        ("Coat Weight", coat),
        ("Coat Roughness", 0.13),
        ("Transmission Weight", transmission),
        ("Alpha", alpha),
        ("IOR", 1.48),
    ]:
        p.inputs[name_].default_value = value
    if glow:
        p.inputs["Emission Color"].default_value = (*color, 1.0)
        p.inputs["Emission Strength"].default_value = glow
    if alpha < 1.0 and hasattr(m, "surface_render_method"):
        m.surface_render_method = "DITHERED"
    m.use_backface_culling = False
    return m


def _weave(material):
    """Pack a periodic 2x2 twill with resolved tow filaments into the glTF."""
    import numpy as np

    im = bpy.data.images.get("Cockpit prepreg • 2x2 twill")
    normal_im = bpy.data.images.get("Cockpit prepreg • tow relief")
    if im is None or normal_im is None:
        n = 256
        y, x = np.mgrid[0:n, 0:n].astype("float32")
        # Eight warp and eight weft tows per tile, laid on a 45-degree bias.
        u = (x + y) * 8 / n
        v = (y - x) * 8 / n
        iu, iv = np.floor(u), np.floor(v)
        fu, fv = u - iu, v - iv
        over = ((iu - iv) % 4) < 2
        cross = np.where(over, fu, fv)
        along = np.where(over, fv, fu)
        ridge = np.sin(np.pi * cross) ** 0.44
        filaments = np.cos(2 * np.pi * (cross * 11 + 0.2 * np.sin(2 * np.pi * along)))
        exposure = (
            22.0
            + 6.0 * ridge
            + 4.0 * np.where(over, 1.0, -1.0) * ridge
            + 2.6 * filaments * ridge
            + 1.9 * np.cos(2 * np.pi * along) * ridge
        )
        px = np.ones((n, n, 4), dtype="float32")
        for k, mul in enumerate([0.945, 0.985, 1.04]):
            px[:, :, k] = np.clip(exposure * mul / 255, 0, 1)
        im = im or bpy.data.images.new("Cockpit prepreg • 2x2 twill", width=n, height=n, alpha=False)
        im.colorspace_settings.name = "sRGB"
        im.pixels.foreach_set(px.ravel())
        im.pack()
        relief = ridge * 0.48 + filaments * ridge * 0.032
        gx = (np.roll(relief, -1, axis=1) - np.roll(relief, 1, axis=1)) * 0.61
        gy = (np.roll(relief, -1, axis=0) - np.roll(relief, 1, axis=0)) * 0.61
        inv = 1.0 / np.sqrt(gx * gx + gy * gy + 1.0)
        px[:, :, 0] = 0.5 - 0.5 * gx * inv
        px[:, :, 1] = 0.5 - 0.5 * gy * inv
        px[:, :, 2] = 0.5 + 0.5 * inv
        normal_im = normal_im or bpy.data.images.new(
            "Cockpit prepreg • tow relief", width=n, height=n, alpha=False
        )
        normal_im.colorspace_settings.name = "Non-Color"
        normal_im.pixels.foreach_set(px.ravel())
        normal_im.pack()
    nodes = material.node_tree.nodes
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = im
    tex.interpolation = "Linear"
    shader = nodes.get("Principled BSDF")
    material.node_tree.links.new(tex.outputs["Color"], shader.inputs["Base Color"])
    normal_tex = nodes.new("ShaderNodeTexImage")
    normal_tex.image = bpy.data.images["Cockpit prepreg • tow relief"]
    normal = nodes.new("ShaderNodeNormalMap")
    normal.inputs["Strength"].default_value = 0.44
    material.node_tree.links.new(normal_tex.outputs["Color"], normal.inputs["Color"])
    material.node_tree.links.new(normal.outputs["Normal"], shader.inputs["Normal"])


def _mesh(coll, name, verts, faces, materials, subd=0, slots=None, uv=None):
    mesh = bpy.data.meshes.new(name + " cage")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    coll.objects.link(obj)
    for mat in materials:
        mesh.materials.append(mat)
    texture = any(
        any(node.type == "TEX_IMAGE" for node in material.node_tree.nodes) for material in materials
    )
    layer = mesh.uv_layers.new(name="Surface UV") if texture else None
    # Orient closed components from their signed volume, including manifold
    # sweeps that run across the vehicle instead of along its centreline.
    from collections import Counter

    incidence = Counter(edge for face in mesh.polygons for edge in face.edge_keys)
    if incidence and all(count == 2 for count in incidence.values()):
        mesh.calc_loop_triangles()
        volume = sum(
            mesh.vertices[a].co.dot(mesh.vertices[b].co.cross(mesh.vertices[c].co))
            for a, b, c in (tri.vertices for tri in mesh.loop_triangles)
        )
        if volume < 0:
            mesh.flip_normals()
    for face in mesh.polygons:
        face.use_smooth = True
        if slots:
            face.material_index = slots[face.index]
        if layer is None:
            continue
        if uv is None:
            norm = face.normal
            dominant = max(range(3), key=lambda k: abs(norm[k]))
            axes = ((1, 2), (0, 2), (0, 1))[dominant]
        for li in face.loop_indices:
            vi = mesh.loops[li].vertex_index
            coord = uv[vi] if uv is not None else (verts[vi][axes[0]] / 0.037, verts[vi][axes[1]] / 0.037)
            layer.data[li].uv = coord
    if subd:
        mod = obj.modifiers.new("Catmull-Clark finish", "SUBSURF")
        mod.levels = subd
        mod.render_levels = subd
        mod.boundary_smooth = "PRESERVE_CORNERS"
        mod.uv_smooth = "PRESERVE_BOUNDARIES"
    return obj


def _tube(coll, name, path, r, material, res=8, closed=False, subd=1):
    """Sweep a circular or elliptic section, transporting its basis along the path."""
    pts = list(map(Vector, path))
    vs = []
    fs = []
    uvs = []
    length = 0.0
    previous = None
    for i, p in enumerate(pts):
        if i:
            length += (p - pts[i - 1]).length
        a = pts[i - 1] if i > 0 or closed else pts[i]
        b = pts[(i + 1) % len(pts)] if i + 1 < len(pts) or closed else pts[i]
        tangent = (b - a).normalized()
        if previous is None:
            ref = Vector((1, 0, 0)) if abs(tangent.x) < 0.9 else Vector((0, 1, 0))
            base = (ref - tangent * ref.dot(tangent)).normalized()
        else:
            base = (previous - tangent * previous.dot(tangent)).normalized()
        perp = tangent.cross(base).normalized()
        previous = base
        ra, rb = r if isinstance(r, tuple) else (r, r)
        for k in range(res):
            t = 2 * PI * k / res
            v = p + base * (ra * math.cos(t)) + perp * (rb * math.sin(t))
            vs.append(tuple(v))
            uvs.append((length / 0.037, res * k / res / 10.0))
    for i in range(len(pts) if closed else len(pts) - 1):
        n = (i + 1) % len(pts)
        for j in range(res):
            k = (j + 1) % res
            fs.append((i * res + j, i * res + k, n * res + k, n * res + j))
    if not closed:
        fs.extend([tuple(reversed(range(res))), tuple((len(pts) - 1) * res + j for j in range(res))])
    return _mesh(coll, name, vs, fs, [material], subd, uv=uvs)


def _swept_strip(coll, name, spans, material, subd=1):
    """A strip of equal-length closed sections, wound from the visible side."""
    k = len(spans[0])
    vs = [tuple(v) for row in spans for v in row]
    fs = []
    for i in range(len(spans) - 1):
        for j in range(k):
            n = (j + 1) % k
            fs.append((i * k + j, (i + 1) * k + j, (i + 1) * k + n, i * k + n))
    fs.extend((tuple(range(k)), tuple((len(spans) - 1) * k + j for j in reversed(range(k)))))
    return _mesh(coll, name, vs, fs, [material], subd)


def _rounded_box(coll, name, loc, dims, mat, edge=0.005):
    x, y, z = loc
    dx, dy, dz = [v / 2 for v in dims]
    verts = [
        (x + sx * dx, y + sy * dy, z + sz * dz)
        for sx, sy, sz in [
            (-1, -1, -1),
            (-1, 1, -1),
            (-1, 1, 1),
            (-1, -1, 1),
            (1, -1, -1),
            (1, 1, -1),
            (1, 1, 1),
            (1, -1, 1),
        ]
    ]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 4, 7, 3), (2, 6, 5, 1), (0, 1, 5, 4), (3, 7, 6, 2)]
    ob = _mesh(coll, name, verts, faces, [mat])
    b = ob.modifiers.new("Machined radii", "BEVEL")
    b.width = edge
    b.segments = 3
    b.harden_normals = True
    ob.modifiers.new("Planar face normals", "WEIGHTED_NORMAL")
    return ob


def _disc(coll, name, center, axis, radius, length, material, count=16):
    n = Vector(axis).normalized()
    a = Vector((0, 0, 1)) if abs(n.z) < 0.90 else Vector((0, 1, 0))
    up = (a - a.dot(n) * n).normalized()
    side = n.cross(up)
    verts = []
    faces = []
    p = Vector(center)
    for axial, rr in [(-0.5, 0.88), (-0.39, 1), (0.33, 1), (0.5, 0.88)]:
        for j in range(count):
            a = 2 * PI * j / count
            verts.append(
                tuple(p + n * length * axial + (up * math.cos(a) + side * math.sin(a)) * radius * rr)
            )
    for i in range(3):
        for j in range(count):
            q = (j + 1) % count
            faces.append((i * count + j, i * count + q, (i + 1) * count + q, (i + 1) * count + j))
    faces.extend([tuple(reversed(range(count))), tuple(3 * count + j for j in range(count))])
    obj = _mesh(coll, name, verts, faces, [material])
    obj.data.polygons[-1].use_smooth = False
    obj.data.polygons[-2].use_smooth = False
    return obj


def palette():
    def make(label, rgb, rough, metal=0, coat=0):
        return _material("RB17 cabin / " + label, rgb, rough, metal, coat)

    m = {
        "carbon": make("graphite twill", (0.020, 0.023, 0.027), 0.571, 0.009, 0.007),
        "gloss": make("tool-finished composite", (0.014, 0.017, 0.021), 0.355, 0.023, 0.025),
        "frit": make("black ceramic border", (0.0048, 0.0068, 0.009), 0.055, 0.04, 0.85),
        "seal": make("bonding rubber", (0.007, 0.010, 0.014), 0.57),
        "liner": make("unlit duct liner", (0.005, 0.006, 0.008), 0.60),
        "frame": make("graphite magnesium", (0.033, 0.038, 0.043), 0.41, 0.47),
        "suede": make("seat microsuede", (0.028, 0.034, 0.042), 0.86),
        "dash": make("anti-glare fascia", (0.011, 0.014, 0.019), 0.85),
        "anneal": make("heat-blued titanium", (0.145, 0.156, 0.210), 0.31, 0.87),
        "harness": make("charcoal harness", (0.013, 0.018, 0.022), 0.72),
        "titanium": make("titanium lip", (0.32, 0.32, 0.306), 0.28, 0.91),
        "oxide": make("fired titanium", (0.128, 0.105, 0.094), 0.39, 0.77),
        "stainless": make("brushed steel", (0.32, 0.35, 0.37), 0.31, 0.85),
        "thumb": make("knurled switches", (0.019, 0.024, 0.030), 0.51, 0.17),
        "display": make("inactive instrument display", (0.018, 0.032, 0.038), 0.18, 0.14, 0.17),
        "ivory": make("switch indices", (0.49, 0.55, 0.56), 0.39, 0.12),
    }
    m["glass"] = _material(
        "RB17 cabin / optically tinted laminate", (0.022, 0.038, 0.057), 0.085, 0, 0.016, 0.16, 0.29
    )
    m["lamp"] = _material("RB17 cabin / shift-light lens", (0.49, 0.55, 0.59), 0.18, 0.06, 0, glow=0.50)
    _weave(m["carbon"])
    _weave(m["gloss"])
    for key, spec in [
        ("carbon", 0.052),
        ("gloss", 0.09),
        ("dash", 0.07),
        ("suede", 0.13),
        ("glass", 0.45),
        ("frit", 0.52),
    ]:
        p = m[key].node_tree.nodes.get("Principled BSDF")
        p.inputs["Specular IOR Level"].default_value = spec
        if key in {"carbon", "gloss"}:
            p.inputs["IOR"].default_value = 1.35
            p.inputs["Coat Roughness"].default_value = 0.28
    for k, material in m.items():
        material["rb17Zone"] = {
            "glass": "GLASS",
            "display": "GLASS",
            "titanium": "METAL",
            "oxide": "METAL",
            "anneal": "METAL",
            "stainless": "METAL",
            "ivory": "METAL",
            "lamp": "HEADLIGHT",
        }.get(k, "CARBON")
    return m


# Roof crown design heights. Smooth circular-bubble fighter-jet canopy arc
# rising cleanly from the rounded wiper plinth over the windscreen to 1.002 m.
CROWN = interpolation(
    [
        (PLINTH_TIP, 0.592),
        (-1.68, 0.604),
        (-1.54, 0.642),
        (-1.37, 0.724),
        (-1.12, 0.835),
        (-0.87, 0.922),
        (-0.63, 0.978),
        (-0.42, 0.998),
        (-0.22, 0.996),
        (-0.02, 0.991),
        (0.12, 0.982),
        (0.25, 0.968),
        (0.45, 0.938),
        (0.72, 0.888),
        (0.98, 0.822),
        (1.27, 0.747),
        (1.57, 0.674),
        (1.86, 0.606),
        (2.17, 0.559),
    ]
)
# Smooth analytic super-elliptical dome cross-section (p = 2.04): C-infinity
# smooth circular canopy arc with horizontal crown tangent and clean sill drop.
ARCH_POWER = 2.04
CAP_LANE = 0.30
CAPTURE = interpolation(
    [
        (-1.86, 0.08),
        (-0.71, 0.124),
        (-0.14, 0.128),
        (0.125, 0.132),
        (0.36, 0.132),
        (0.66, 0.128),
        (1.02, 0.120),
        (1.39, 0.112),
        (1.75, 0.109),
        (2.17, 0.116),
    ]
)


def bezier(a, b, c, d, t):
    u = 1 - t
    return tuple(
        u * u * u * i + 3 * u * u * t * j + 3 * u * t * t * k + t * t * t * l
        for i, j, k, l in zip(a, b, c, d)
    )


def _arc_height(y):
    y = min(1.0, max(0.0, y))
    return (1.0 - y ** ARCH_POWER) ** (1.0 / ARCH_POWER)


# Dense values here are a lookup of the analytic arch, independent of the
# car's dimensions. They only accelerate flange-normal and trim calculations.
ARCH_LOOKUP = [_arc_height(i / 480) for i in range(481)]


def arch(y):
    y = abs(y) * 480
    i = min(479, int(y))
    t = min(1.0, y - i)
    return ARCH_LOOKUP[i] * (1 - t) + ARCH_LOOKUP[i + 1] * t


def _cap_fraction(x):
    w = canopy_join(x)[0]
    return 0.30 + (CAPTURE(x)[0] / max(0.15, w) - 0.30) * smooth((x + 0.79) / 0.62)


def breadth_ratio(x, s):
    a = abs(s)
    c = _cap_fraction(x)
    f = c * a / CAP_LANE if a <= CAP_LANE else c + (1.0 - c) * (a - CAP_LANE) / (1.0 - CAP_LANE)
    return math.copysign(f, s)


def skin_y(x, y):
    half, base = canopy_join(x)
    r = abs(y) / max(0.000001, half)
    z = base + (CROWN(x)[0] - base) * arch(min(1.0, r))
    # The plenum approaches its forward bellmouth over a depressed apron. Its
    # exit opens onto the heat-shielded trough below the oval titanium pipe.
    inward = max(0.0, 1.0 - (abs(y) / CAPTURE(x)[0]) ** 3) ** 2
    front_drop = 0.026 * smooth((x + 0.16) / 0.18) * (1.0 - smooth((x - 0.15) / 0.25))
    back_drop = 0.066 * smooth((x - 1.45) / 0.30) * (1.0 - smooth((x - 1.86) / 0.29))
    return Vector((x, y, z - (front_drop + back_drop) * inward))


def skin(x, s):
    return skin_y(x, canopy_join(x)[0] * breadth_ratio(x, s))


def normal(x, s):
    half = canopy_join(x)[0]
    y = half * breadth_ratio(x, s)
    eps = 0.0003
    ax = skin_y(x + eps, y) - skin_y(x - eps, y)
    ay = skin_y(x, y + eps) - skin_y(x, y - eps)
    return ax.cross(ay).normalized()


def uvskin(x, s):
    return x / 0.033, breadth_ratio(x, s) * canopy_join(x)[0] * 1.22 / 0.033


# Three independently bonded optical panes. The windscreen returns around the
# A-post bases. Only the compact U-shaped wiper plinth ahead of it is exposed carbon.
def screen_front(s):
    rr = abs(s)
    # Compact rounded windscreen foot hugging right behind the wiper plinth.
    return -1.515 + 0.048 * rr**2 + 0.115 * rr**6


def screen_header(s):
    rr = abs(s)
    return -0.735 + 0.215 * math.exp(-(((rr - 0.50) / 0.30) ** 2)) - 0.065 * rr**3


def pillar_width(s):
    # Flush continuous glazing sweeps over the recessed structural A-pillar
    # beam, leaving only a crisp 5 mm flush gullwing parting seam across the
    # glass while keeping full roof-hoop carbon breadth on the upper crown.
    return 0.020 - 0.0155 * smooth((abs(s) - 0.50) / 0.10)


def door_end(s):
    rr = abs(s)
    # Crisp forward-leaning fighter-jet diagonal trailing edge on the side glazing,
    # keeping the roof hoop seam well ahead of the dorsal scoop apron.
    t = max(0.0, (rr - 0.56) / 0.44)
    return -0.170 + 0.255 * (t**0.92)


def intake_apron(s):
    r = min(1.0, abs(s) / CAP_LANE)
    return -0.044 + 0.155 * r**3


def nozzle_apron(s):
    r = min(1.0, abs(s) / CAP_LANE)
    return 1.855 - 0.10 * r**3


SLOT_X = [0.224, 0.286, 0.348, 0.410]
PLENUM_STATIONS = sorted(
    {
        0.111,
        0.126,
        0.155,
        0.174,
        0.20,
        0.45,
        0.49,
        0.56,
        0.67,
        0.81,
        0.96,
        1.11,
        1.22,
        1.30,
        1.39,
        1.50,
        1.61,
        1.70,
        1.744,
        1.755,
        *(round(x + dt, 5) for x in SLOT_X for dt in (-0.006, 0.0, 0.008, 0.014)),
    }
)
Q = (0.0, 0.014, 0.031, 0.051, 0.075, 0.11, 0.17, 0.27, 0.42, 0.58, 0.72, 0.815, 0.91, 0.969, 1.0)
QFULL = [-q for q in Q[:0:-1]] + list(Q)
FLOOR_Q = (0.0, 0.28, 0.58, 0.79, 0.91, 1.0)
FLOOR_QFULL = [-q for q in FLOOR_Q[:0:-1]] + list(FLOOR_Q)
# Only a few millimetres of black ceramic remain between the side glass
# and the common belt flange. The last three loops support this bonded edge.
DOOR_TOP = 0.585
SIDE = (0.40, 0.49, 0.568, DOOR_TOP, 0.610, 0.680, 0.765, 0.855, 0.928, 0.977, 0.996, 0.999, 1.0)
ABS_S = tuple(q * CAP_LANE for q in FLOOR_Q) + SIDE
SVAL = [-s for s in ABS_S[:0:-1]] + list(ABS_S)


def row_layout():
    rows = []
    add = lambda kind, fn: rows.append((kind, fn))
    for x in [PLINTH_SHOULDER, -1.695, -1.630]:
        add("carbon", lambda s, x=x: x)
    for f in [0.32, 0.71, 1.0]:
        add("carbon", lambda s, f=f: -1.630 + (screen_front(s) + 1.630) * f)
    for f in [0.014, 0.19, 0.40, 0.62, 0.83, 0.985, 1.0]:
        add("screen", lambda s, f=f: screen_front(s) + (screen_header(s) - screen_front(s)) * f)
    for f in [0.20, 0.72, 1.0]:
        add("pillar", lambda s, f=f: screen_header(s) + pillar_width(s) * f)
    for f in [0.018, 0.22, 0.47, 0.72, 0.92, 0.982, 1.0]:
        add("door", lambda s, f=f: (screen_header(s) + pillar_width(s)) * (1 - f) + door_end(s) * f)
    for f in [0.075, 0.42, 0.86, 1.0]:
        add("shell", lambda s, f=f: door_end(s) * (1 - f) + intake_apron(s) * f)
    for x in PLENUM_STATIONS[1:-1]:
        add("bay", lambda s, x=x: x)
    add("bay", nozzle_apron)
    for f in [0.10, 0.41, 0.79, 0.975, 1.0]:
        add("tail", lambda s, f=f: nozzle_apron(s) * (1 - f) + 2.17 * f)
    return rows


def _warped_s(x, s):
    """Round door-glass top corners while leaving the sill and mounting width fixed."""
    a = abs(s)
    if a <= DOOR_TOP:
        # The gullwing roof cut sweeps inboard as it clears the header. This
        # splits two separately removable door shells around the fixed hoop.
        flap = interpolation_rail(x)[0]
        if a <= 0.40:
            a = a * flap / 0.40
        else:
            a = flap + (DOOR_TOP - flap) * (a - 0.40) / (DOOR_TOP - 0.40)
    if abs(s) < 0.49 or a > 0.985:
        return math.copysign(a, s)
    corner = math.exp(-(((x - screen_header(s) - pillar_width(s)) / 0.08) ** 2)) + math.exp(
        -(((x - door_end(s)) / 0.075) ** 2)
    )
    dis = (
        0.026 * math.exp(-(((a - DOOR_TOP) / 0.075) ** 2)) - 0.020 * math.exp(-(((a - 0.957) / 0.05) ** 2))
    ) * corner
    return math.copysign(a + dis, s)


interpolation_rail = interpolation(
    [
        (-1.86, 0.40),
        (-0.77, 0.47),
        (-0.62, 0.54),
        (-0.53, 0.51),
        (-0.42, 0.40),
        (-0.32, 0.267),
        (-0.20, 0.226),
        (-0.05, 0.23),
        (0.022, 0.292),
        (0.10, 0.40),
        (2.17, 0.40),
    ]
)


def cabin_cassette(coll, m):
    rows = row_layout()
    total = len(SVAL)
    pos = []
    uv = []
    ns = []
    for _, fx in rows:
        for s in SVAL:
            x = fx(s)
            sy = _warped_s(x, s)
            p = skin(x, sy)
            n = normal(x, sy)
            p.z -= 0.0029 * smooth((abs(s) - 0.98) / 0.02)
            p.y += math.copysign(
                0.0018 * smooth((abs(s) - 0.985) / 0.015) * smooth((x-PLINTH_TIP) / 0.025), s
            )
            pos.append(p)
            uv.append(uvskin(x, sy))
            ns.append(n)
    regions = defaultdict(list)
    for i in range(len(rows) - 1):
        band = rows[i + 1][0]
        for j in range(total - 1):
            u = (SVAL[j] + SVAL[j + 1]) * 0.5
            s = abs(u)
            owner = "frame"
            material = 0
            if band == "bay" and s < CAP_LANE:
                continue
            if band == "screen" and s < 0.9993:
                owner = "windscreen"
            elif band == "door" and DOOR_TOP < s < 0.9993:
                owner = "window L" if u < 0 else "window R"
            elif band == "pillar" and 0.50 < s < 0.998:
                material = 1
            elif s > 0.998:
                material = 2
            if owner == "frame" and band in {"door", "shell"} and s > 0.4:
                owner = "door shell L" if u < 0 else "door shell R"
            k = i * total + j
            regions[owner].append(((k, k + total, k + total + 1, k + 1), material))

    # A half-disc laid out as an ordinary quad grid. Its three free sides
    # follow the same round die as the silver clamshell. The straight aft edge
    # is welded into the existing cassette. No triangles converge at the nose.
    rows_to_join = []
    for longitudinal in (-1., -.75, -.40):
        row = []
        for j in range(total):
            lateral = pos[j].y / (canopy_join(PLINTH_SHOULDER)[0] + .0018)
            u = longitudinal * math.sqrt(1.-.5*lateral*lateral)
            v = lateral * math.sqrt(1.-.5*longitudinal*longitudinal)
            x = PLINTH_SHOULDER + (PLINTH_SHOULDER-PLINTH_TIP)*u
            # A widening ellipse carries the designed .175 tangent into the
            # straight section. The fraction stays finite at the centre pole.
            circle_breadth = math.sqrt(max(0.,1.-u*u))
            fraction = v/circle_breadth if circle_breadth>1e-8 else 0.
            half,height = canopy_join(x)
            p = skin_y(x,half*fraction)
            p.z -= .0029*smooth((abs(fraction)-.98)/.02)
            p.y += math.copysign(.0018*smooth((abs(fraction)-.985)/.015)*smooth((x-PLINTH_TIP)/.025),fraction)
            row.append(len(pos));pos.append(p);ns.append(face_normal(x,p.y));uv.append((p.x/.033,p.y*1.22/.033))
        rows_to_join.append(row)
    rows_to_join.append(list(range(total)))
    for fore,aft in zip(rows_to_join,rows_to_join[1:]):
        for j in range(total-1):
            regions['frame'].append(((fore[j],aft[j],aft[j+1],fore[j+1]),0))

    def patches(owner):
        entries = regions[owner]
        glass = owner in {"windscreen", "window L", "window R"}
        door = owner.startswith("door shell")
        indices = sorted({v for f, _ in entries for v in f})
        lookup = {v: i for i, v in enumerate(indices)}
        vv = [tuple(pos[k] - ns[k] * (0.00045 if glass else 0)) for k in indices]
        uu = [uv[k] for k in indices]
        ff = []
        mi = []
        from collections import Counter

        count = Counter(tuple(sorted((f[j], f[(j + 1) % 4]))) for f, _ in entries for j in range(4))
        # Draw each removable door a millimetre in from its actual opening.
        # Its vertical mould return remains visible against the fixed coaming.
        drifts = defaultdict(lambda: Vector((0.0, 0.0, 0.0)))
        if door:
            for f, _ in entries:
                for a, b in zip(f, f[1:] + f[:1]):
                    if count[tuple(sorted((a, b)))] == 1:
                        d = (ns[a] + ns[b]).normalized().cross((pos[b] - pos[a]).normalized())
                        drifts[a] += d
                        drifts[b] += d
            for k, v in drifts.items():
                vv[lookup[k]] = tuple(pos[k] + v.normalized() * 0.0012)
        depth = 0.0039 if glass else 0.0064
        inner = {}

        def below(orig):
            if orig not in inner:
                inner[orig] = len(vv)
                vv.append(tuple(pos[orig] - ns[orig] * (depth + (0.00045 if glass else 0))))
                uu.append(uv[orig])
            return inner[orig]

        for f, slot in entries:
            r0, c0 = divmod(f[0], total)
            u_mid = abs((SVAL[c0] + SVAL[c0 + 1]) * 0.5)
            # Crisp flush gloss-black ceramic bezel frames the outer glass
            # perimeter, while leaving the A-pillar sweep clear continuous glass
            # over the recessed carbon A-pillar structural beam beneath.
            border = False
            if glass:
                at_lead = rows[r0][0] != rows[r0 + 1][0]
                at_trail = r0 + 2 < len(rows) and rows[r0 + 1][0] != rows[r0 + 2][0]
                if owner == "windscreen":
                    first = at_lead or (at_trail and u_mid <= DOOR_TOP + 0.01)
                else:
                    first = at_trail
                side = u_mid > 0.980 or (owner.startswith("window") and u_mid < 0.612)
                border = first or side
            ff.append(tuple(lookup[k] for k in f))
            mi.append(int(border) if glass else slot)
            if glass:
                ff.append(tuple(below(k) for k in reversed(f)))
                mi.append(0)
            for a, b in zip(f, f[1:] + f[:1]):
                if count[tuple(sorted((a, b)))] != 1:
                    continue
                ff.append((lookup[b], lookup[a], below(a), below(b)))
                mi.append(1 if glass else 2)
        mats = [m["glass"], m["frit"]] if glass else [m["carbon"], m["frit"], m["seal"]]
        part = _mesh(
            coll,
            (
                "Glazing • " + owner + " laminate"
                if glass
                else (
                    "Door • " + owner[-1] + " composite gullwing"
                    if door
                    else "Cockpit • carbon frame and engine coaming"
                )
            ),
            vv,
            ff,
            mats,
            1,
            mi,
            uu,
        )
        # The mould return has a controlled, tight edge. Weighted creases keep
        # its radius from inheriting the much broader spacing of roof stations.
        rim_edges = {tuple(sorted((lookup[a], lookup[b]))) for (a, b), n in count.items() if n == 1}
        crease = part.data.attributes.new("crease_edge", "FLOAT", "EDGE")
        for edge in part.data.edges:
            if edge.key in rim_edges:
                crease.data[edge.index].value = 0.75 if glass else 0.72
        return part

    for key in ["frame", "door shell L", "door shell R", "windscreen", "window L", "window R"]:
        patches(key)

    # Structural carbon A-pillar beams recessed cleanly beneath the continuous
    # wrap-around canopy glass so the beam reads inside the dome without
    # breaking the smooth outer glazing reflection.
    for side, lab in ((-1, "L"), (1, "R")):
        spans = []
        for i in range(13):
            ss = 0.54 + (0.996 - 0.54) * i / 12
            xc = screen_header(ss) + 0.5 * pillar_width(ss)
            s_signed = side * ss
            hw = 0.014 + 0.008 * smooth((ss - 0.55) / 0.44)
            p_fore = skin(xc - hw, _warped_s(xc - hw, s_signed))
            p_aft = skin(xc + hw, _warped_s(xc + hw, s_signed))
            n_fore = normal(xc - hw, _warped_s(xc - hw, s_signed))
            n_aft = normal(xc + hw, _warped_s(xc + hw, s_signed))
            spans.append(
                [
                    p_fore - n_fore * 0.0055,
                    p_aft - n_aft * 0.0055,
                    p_aft - n_aft * 0.0220,
                    p_fore - n_fore * 0.0220,
                ]
            )
        _swept_strip(coll, f"Cockpit • structural A-pillar beam {lab}", spans, m["carbon"], subd=1)


ROOF_TOP = interpolation(
    [
        (0.057, 1.038),
        (0.153, 1.046),
        (0.34, 1.032),
        (0.54, 0.996),
        (0.8, 0.948),
        (1.04, 0.898),
        (1.28, 0.840),
        (1.52, 0.766),
        (1.59, 0.748),
    ]
)
SAIL_RISE = interpolation(
    [
        (0.15, 0),
        (0.24, 0.018),
        (0.48, 0.072),
        (0.77, 0.132),
        (1.02, 0.188),
        (1.16, 0.207),
        (1.24, 0.200),
        (1.34, 0.154),
        (1.45, 0.068),
        (1.56, 0),
    ]
)
# Smooth rounded bullet dome behind the oval roof scoop (zero square corners).
COVER_SECTION = interpolation(
    [
        (0, 1),
        (0.18, 0.960),
        (0.38, 0.855),
        (0.58, 0.655),
        (0.75, 0.400),
        (0.89, 0.165),
        (0.97, 0.030),
        (1, 0),
    ]
)
FIN_SECTION = interpolation(
    [(0, 1), (0.014, 0.997), (0.031, 0.919), (0.051, 0.320), (0.075, 0.018), (0.11, 0), (1, 0)]
)


class ShellNet:
    """Weld neighbouring panels at their designed common edges before subdivision."""

    def __init__(self):
        self.positions = []
        self.uv = []
        self.faces = []
        self.slots = []
        self.lookup = {}

    def point(self, p, uv=None):
        key = tuple(round(v, 8) for v in p)
        if key not in self.lookup:
            self.lookup[key] = len(self.positions)
            self.positions.append(tuple(p))
            self.uv.append(uv or (p[0] / 0.033, p[1] / 0.033))
        return self.lookup[key]

    def face(self, points, slot=0):
        p = tuple(dict.fromkeys(points))
        if len(p) >= 3:
            self.faces.append(p)
            self.slots.append(slot)

    def strip(self, a, b, slot=0, closed=False, reverse=False):
        for j in range(len(a) if closed else len(a) - 1):
            k = (j + 1) % len(a)
            f = (a[j], b[j], b[k], a[k])
            self.face(f[::-1] if reverse else f, slot)

    def object(self, coll, name, mats, level=1):
        return _mesh(coll, name, self.positions, self.faces, mats, level, self.slots, self.uv)


def hood_point(station, q):
    # The crown overhangs both ports. Its hem terminates in the roof coaming.
    aq = abs(q)
    fore = 0.048 * (1 - smooth((station - 0.111) / 0.16))
    aft = 0.211 * smooth((station - 1.21) / (0.545))
    x = station - (fore + aft) * (1 - aq**2.6)
    # The paired louvre lips sweep back into the clamshell toward the shoulders.
    x += (
        0.017
        * math.sin(PI * aq * 0.9)
        * smooth((station - 0.145) / 0.061)
        * (1 - smooth((station - 0.428) / 0.13))
    )
    half = CAPTURE(x)[0]
    y = q * half
    p = skin_y(x, y)
    centre = skin_y(x, 0).z
    p.z += max(0.0, ROOF_TOP(x)[0] - centre) * COVER_SECTION(aq)[0]
    p.z += SAIL_RISE(x)[0] * FIN_SECTION(aq)[0]
    return p


def mouth(front, theta, metal=False):
    """Port perimeter in its oblique mounting plane, in physical dimensions."""
    sn, cs = math.sin(theta), math.cos(theta)
    if front:
        exponent = 0.82
        cy = math.copysign(abs(sn) ** exponent, sn)
        cz = math.copysign(abs(cs) ** exponent, cs)
        z = 0.995 + 0.0358 * cz
        return Vector((0.021 + 0.46 * (z - 0.958), 0.107 * cy, z))
    exponent = 0.815 if metal else 0.735
    yy = math.copysign(abs(sn) ** exponent, sn)
    zz = math.copysign(abs(cs) ** exponent, cs)
    if metal:
        return Vector((1.682 - 0.0780 * zz, 0.0820 * yy * (1.0 + 0.013 * zz), 0.682 + 0.0600 * zz))
    return Vector((1.684 - 0.0920 * zz, 0.0990 * yy * (1.0 + 0.015 * zz), 0.675 + 0.0715 * zz))


def _crown_ports(net, front, cap_row):
    # Pair the upper panel and approach floor around the open oval. Its upper
    # and lower corners each have their own correspondence on the formed lip.
    arc = [math.asin(q) for q in QFULL]
    base = []
    for q in FLOOR_QFULL:
        s = CAP_LANE * q
        x = intake_apron(s) if front else nozzle_apron(s)
        base.append(net.point(skin(x, _warped_s(x, s))))
    outer = list(cap_row) + list(reversed(base[1:-1]))
    angles = arc + [PI - math.asin(q) for q in reversed(FLOOR_QFULL[1:-1])]
    pos = [Vector(net.positions[k]) for k in outer]
    lips = [mouth(front, a) for a in angles]
    direction = Vector((-1, 0, 0.38) if front else (1, 0, 1.29)).normalized()
    center = (mouth(front, 0) + mouth(front, PI)) * 0.5
    radial = [(p - center - direction * (p - center).dot(direction)).normalized() for p in lips]
    previous = outer
    for f in [0.24, 0.59, 0.85, 1.0]:
        row = []
        for a, b, r in zip(pos, lips, radial):
            # Hermite fillet from the carbon flank to the rolled opening.
            p = a.lerp(b, f)
            p += direction * (0.004 * math.sin(PI * f)) + r * (0.0025 * (f**2))
            row.append(net.point(p))
        net.strip(previous, row, 1 if f >= 0.85 else 0, True, reverse=front)
        previous = row
    for inset, axial, slot in [
        (0.0011, 0.0013, 1),
        (-0.0010, 0.0019, 1),
        (-0.0028, 0.0, 1),
        (-0.0035, -0.010, 1),
    ]:
        row = [net.point(p + r * inset + direction * axial) for p, r in zip(lips, radial)]
        net.strip(previous, row, slot, True, reverse=front)
        previous = row
    for d in ([0.042, 0.11, 0.20, 0.27] if front else [0.043, 0.082]):
        span = 1.0 + (0.11 if front else -0.08) * smooth(d / 0.21)
        row = []
        for p, r in zip(lips, radial):
            v = center + (p - center) * span - direction * d - r * 0.004
            if front:
                v.z -= 0.18 * smooth((d - 0.04) / 0.24)
            row.append(net.point(v))
        net.strip(previous, row, 2, True, reverse=front)
        previous = row
    return angles


def engine_clamshell(coll, m):
    net = ShellNet()
    rows = []
    for x in PLENUM_STATIONS:
        row = []
        for q in QFULL:
            p = hood_point(x, q)
            row.append(
                net.point(
                    p,
                    (
                        p.x / 0.033,
                        (math.copysign(abs(p.y) + SAIL_RISE(p.x)[0] * (1 - FIN_SECTION(abs(q))[0]), q))
                        / 0.033,
                    ),
                )
            )
        rows.append(row)
    removed = set()
    for i, (a, b) in enumerate(zip(PLENUM_STATIONS, PLENUM_STATIONS[1:])):
        xm = (a + b) * 0.5
        for j, (u, v) in enumerate(zip(QFULL, QFULL[1:])):
            cent = abs((u + v) * 0.5)
            if 0.14 < cent < 0.66 and any(st < xm < st + 0.008 for st in SLOT_X):
                removed.add((i, j))
    for i in range(len(rows) - 1):
        for j in range(len(QFULL) - 1):
            a, b = rows[i], rows[i + 1]
            f = (a[j], b[j], b[j + 1], a[j + 1])
            if (i, j) not in removed:
                net.face(f)
                continue
            # A real open cut with a short moulded return. The next strip is a
            # separate sloping blade visible beyond the lip, leaving clear air.
            for k, adj in enumerate([(i, j - 1), (i + 1, j), (i, j + 1), (i - 1, j)]):
                if adj in removed:
                    continue
                v, w = f[k], f[(k + 1) % 4]
                iv = net.point(Vector(net.positions[v]) + Vector((0.0016, 0, -0.007)))
                iw = net.point(Vector(net.positions[w]) + Vector((0.0016, 0, -0.007)))
                net.face((v, w, iw, iv), 2)
            l0 = net.point(Vector(net.positions[f[0]]) + Vector((0.003, 0, -0.010)))
            l1 = net.point(Vector(net.positions[f[1]]) + Vector((0.005, 0, -0.019)))
            l2 = net.point(Vector(net.positions[f[2]]) + Vector((0.005, 0, -0.019)))
            l3 = net.point(Vector(net.positions[f[3]]) + Vector((0.003, 0, -0.010)))
            net.face((l0, l1, l2, l3), 1)
    for j in [0, -1]:
        edge = [r[j] for r in rows]
        inset = []
        for v in edge:
            p = Vector(net.positions[v])
            p.z -= 0.004
            p.y -= math.copysign(0.001, p.y)
            inset.append(net.point(p))
        net.strip(edge, inset, 2, reverse=j == -1)
    _crown_ports(net, True, rows[0])
    _crown_ports(net, False, rows[-1])
    net.object(
        coll,
        "Engine • integrated fin, ram intake, louvres and exhaust saddle",
        [m["carbon"], m["gloss"], m["liner"]],
        1,
    )
    # The actual metal pipe is smaller than the carbon exhaust cut-out, recessed
    # behind it and swept upward. The divider is welded inside the pipe.
    exhaust = ShellNet()
    count = 36
    angles = [PI * 2 * i / count for i in range(count)]
    n = Vector((1, 0, 1.35)).normalized()
    center = (mouth(False, 0, True) + mouth(False, PI, True)) * 0.5
    last = None
    for d, r, slot in [
        (-0.095, 0.90, 1),
        (-0.054, 0.943, 1),
        (-0.018, 0.978, 2),
        (-0.006, 0.997, 0),
        (-0.002, 1.0, 0),
        (0, 1.0, 0),
        (0.001, 0.987, 0),
        (-0.001, 0.965, 0),
        (-0.008, 0.962, 1),
        (-0.045, 0.930, 1),
        (-0.110, 0.863, 1),
        (-0.159, 0.815, 3),
        (-0.222, 0.652, 3),
        (-0.272, 0.574, 3),
    ]:
        row = [exhaust.point(center + (mouth(False, a, True) - center) * r + n * d) for a in angles]
        if last is not None:
            exhaust.strip(last, row, slot, True)
        last = row
    exhaust.face(last[::-1], 3)
    exhaust.object(
        coll, "V10 • inset split titanium outlet", [m["titanium"], m["oxide"], m["anneal"], m["liner"]], 1
    )
    splitter = ShellNet()
    up = Vector((-n.z, 0, n.x))
    prev = None
    for depth, reach in [(-0.004, 0.085), (-0.009, 0.089), (-0.051, 0.087), (-0.094, 0.079)]:
        st = center + n * depth
        pts = [
            st + Vector((0, y, 0)) + up * z
            for y, z in [
                (-0.0016, reach),
                (0.0016, reach),
                (0.0016, -reach * 0.88),
                (-0.0016, -reach * 0.88),
            ]
        ]
        ring = [splitter.point(p) for p in pts]
        if prev is not None:
            splitter.strip(prev, ring, 0, True)
        else:
            splitter.face(ring)
        prev = ring
    splitter.face(prev[::-1])
    splitter.object(coll, "V10 • welded internal divider", [m["oxide"]], 1)


def build(stage="complete"):
    coll = bpy.data.collections.new("Canopy and cockpit")
    bpy.context.scene.collection.children.link(coll)
    materials = palette()
    cabin_cassette(coll, materials)
    engine_clamshell(coll, materials)
    if stage == "complete":
        cockpit_interior(coll, materials)
        trim_hardware(coll, materials)
    return coll


# Longitudinal section of an offset racing seat. Width and wrap are measured
# normal to the seat pan, so the same physical section also models the backrest.
SEAT_RIBS = (
    (-0.780, 0.348, 0.139, 0.040),
    (-0.756, 0.342, 0.154, 0.047),
    (-0.630, 0.286, 0.165, 0.062),
    (-0.498, 0.252, 0.170, 0.076),
    (-0.414, 0.246, 0.168, 0.085),
    (-0.348, 0.263, 0.165, 0.095),
    (-0.286, 0.330, 0.158, 0.094),
    (-0.228, 0.434, 0.148, 0.093),
    (-0.158, 0.554, 0.160, 0.101),
    (-0.105, 0.638, 0.183, 0.118),
    (-0.071, 0.684, 0.182, 0.099),
    (-0.052, 0.709, 0.174, 0.083),
    (-0.039, 0.729, 0.139, 0.055),
    (-0.008, 0.762, 0.098, 0.040),
    (0.058, 0.832, 0.089, 0.029),
    (0.070, 0.845, 0.085, 0.021),
)


def bucket(coll, m, side, yc, offset):
    """Moulded structural seat, two cut-through shoulder slots and trimmed pads."""
    ts = (-1.0, -0.957, -0.80, -0.68, -0.36, 0, 0.36, 0.68, 0.80, 0.957, 1.0)

    def pt(i, t, cushion=0.0):
        x, z, width, bolster = SEAT_RIBS[i]
        a = SEAT_RIBS[max(0, i - 1)]
        b = SEAT_RIBS[min(len(SEAT_RIBS) - 1, i + 1)]
        normal = Vector((a[1] - b[1], 0, b[0] - a[0])).normalized()
        return Vector((x + offset, yc + width * t, z)) + normal * (bolster * abs(t) ** 2.9 + cushion)

    net = ShellNet()
    holes = {(10, 3), (10, 6)}
    front = [
        [net.point(pt(i, t), (t * 0.166 / 0.033, i * 0.047 / 0.033)) for t in ts]
        for i in range(len(SEAT_RIBS))
    ]
    back = [
        [net.point(pt(i, t, -0.010), (t * 0.166 / 0.033, i * 0.047 / 0.033)) for t in ts]
        for i in range(len(SEAT_RIBS))
    ]
    nr = len(front) - 1
    nc = len(ts) - 1
    for i in range(nr):
        for j in range(nc):
            if (i, j) in holes:
                continue
            inds = ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))
            a = [front[u][v] for u, v in inds]
            b = [back[u][v] for u, v in inds]
            net.face(a)
            net.face(b[::-1])
            for k, neighbor in enumerate(((i, j - 1), (i + 1, j), (i, j + 1), (i - 1, j))):
                ix, jx = neighbor
                if ix < 0 or ix >= nr or jx < 0 or jx >= nc or neighbor in holes:
                    nxt = (k + 1) % 4
                    net.face((a[nxt], a[k], b[k], b[nxt]))
    label = "Seat " + side + " • "
    net.object(coll, label + "CFRP shell with harness pass-throughs", [m["carbon"]])

    def pad(name, ribs, halfwidths, thickness):
        spans = []
        for i, w in zip(ribs, halfwidths):
            spans.append(
                [
                    pt(i, t * w, offset)
                    for t, offset in (
                        (-1, 0.004),
                        (-1, thickness * 0.60),
                        (-0.76, thickness),
                        (0, thickness * 1.14),
                        (0.76, thickness),
                        (1, thickness * 0.60),
                        (1, 0.004),
                        (0.75, 0.001),
                        (-0.75, 0.001),
                    )
                ]
            )
        _swept_strip(coll, label + name, spans, m["suede"])

    pad("pelvis and knee cushion", range(7), (0.77, 0.84, 0.84, 0.82, 0.79, 0.70, 0.65), 0.023)
    pad("lumbar and thoracic cushion", range(6, 11), (0.63, 0.70, 0.73, 0.68, 0.48), 0.026)
    pad("head restraint", range(12, 16), (0.56, 0.82, 0.84, 0.76), 0.026)
    # Four-point restraint straps emerge out of the seat rather than terminating
    # on the shoulder surface. Their thin rectangular section remains physical.
    for sign in (-1, 1):
        straps = []
        for i, t, d, w in [
            (11, 0.51, -0.003, 0.014),
            (10, 0.51, 0.011, 0.018),
            (9, 0.44, 0.029, 0.020),
            (8, 0.36, 0.032, 0.020),
            (7, 0.32, 0.034, 0.021),
            (6, 0.28, 0.037, 0.020),
            (5, 0.16, 0.045, 0.014),
        ]:
            p = pt(i, t * sign, d)
            dy = Vector((0, w, 0))
            n = (pt(i, t * sign, 0.01) - pt(i, t * sign)).normalized() * 0.0023
            straps.append((p - dy, p - dy + n, p + dy + n, p + dy))
        _swept_strip(coll, label + "shoulder harness", straps, m["harness"])
    pin = pt(5, 0, 0.054)
    _disc(coll, label + "cam-lock clasp", pin, (-0.83, 0, 0.55), 0.021, 0.010, m["frame"], 16)


def passenger_cell(coll, m):
    # A stepped structural trough connects both sills and seals the footwell.
    net = ShellNet()
    previous = None
    for x in (-1.50, -1.43, -1.21, -1.02, -0.84, -0.60, -0.30, 0.01, 0.145, 0.25, 0.265):
        w, edge = canopy_join(x)
        low = 0.203 + 0.027 * smooth((-x - 0.74) / 0.71)
        profile = (
            (0.997, edge - 0.014),
            (0.98, edge - 0.008),
            (0.944, edge - 0.015),
            (0.927, edge - 0.072),
            (0.857, 0.394),
            (0.732, low + 0.023),
            (0.64, low),
        )
        yz = [(-f * w, z) for f, z in profile] + [(f * w, z) for f, z in reversed(profile)]
        row = [net.point((x, y, z)) for y, z in yz]
        if previous is not None:
            net.strip(previous, row)
        else:
            net.face(row)
        previous = row
    net.face(previous[::-1])
    net.object(coll, "Monocoque • stepped lower cockpit liner", [m["liner"]])
    # The firewall follows the raked rear hoop and closes the line of sight from
    # the windshield to the engine bay, including the upper shoulder volume.
    shell = []
    for x in (0.143, 0.151, 0.175, 0.221):
        w = canopy_join(x)[0]
        sections = [(x, -w * 0.925, 0.210), (x, -w * 0.958, 0.43)]
        for s in (-0.987, -0.92, -0.77, -0.53, -0.25, 0, 0.25, 0.53, 0.77, 0.92, 0.987):
            p = skin(x, s)
            z = p.z - 0.012
            sections.append((x + (z - 0.65) * 0.18, p.y, z))
        sections.extend([(x, w * 0.958, 0.43), (x, w * 0.925, 0.210)])
        shell.append(sections)
    _swept_strip(coll, "Monocoque • upholstered engine firewall", shell, m["liner"])
    # Crown-height windshield lower backing. A broad continuous top over the
    # footwell makes the windscreen opaque to road and wheelhouse light.
    dash = ShellNet()
    last = None
    spans = (
        -1,
        -0.966,
        -0.85,
        -0.80,
        -0.57,
        -0.36,
        -0.30,
        -0.13,
        0,
        0.13,
        0.30,
        0.36,
        0.57,
        0.80,
        0.85,
        0.966,
        1,
    )
    for x in (-1.48, -1.42, -1.25, -1.08, -1.015, -0.993, -0.981, -0.967, -0.885, -0.82, -0.79):
        w, _ = canopy_join(x)
        row = []
        for t in spans:
            py = w * 0.973 * t
            edge = skin_y(x, py).z
            top = (
                0.549
                + 0.12 * smooth((x + 1.46) / 0.60)
                - 0.020 * t * t
                + 0.017 * math.exp(-(((abs(t) - 0.49) / 0.24) ** 2))
            )
            top = min(top, edge - 0.020)
            row.append(dash.point((x, py, top)))
        if last is not None and x != -0.981:
            dash.strip(last, row)
        elif last is not None:
            # Two demister outlets cut through the scuttle. A recessed channel
            # and top edge return are continuous with the surrounding dash.
            for j, (a, b) in enumerate(zip(spans, spans[1:])):
                upper = (last[j], row[j], row[j + 1], last[j + 1])
                v = (a + b) * 0.5
                if not 0.36 < abs(v) < 0.80:
                    dash.face(upper)
                    continue
                inside = [
                    dash.point(Vector(dash.positions[k]) + Vector((0.005, 0, -0.016))) for k in upper
                ]
                for e, gate in enumerate((abs(a) in (0.36, 0.80), True, abs(b) in (0.36, 0.80), True)):
                    n = (e + 1) % 4
                    if gate:
                        dash.face((upper[e], upper[n], inside[n], inside[e]), 1)
                dash.face(inside, 1)
        last = row
    # The rolled rear edge becomes the upper fascia above both knees.
    cliff = last
    for dx, dz in ((0.010, -0.008), (0.019, -0.036), (0.004, -0.065), (-0.036, -0.084)):
        row = [dash.point(Vector(dash.positions[v]) + Vector((dx, 0, dz))) for v in cliff]
        dash.strip(last, row)
        last = row
    dash.object(coll, "Fascia • anti-glare scuttle and knee edge", [m["dash"], m["liner"]])
    for sign in (-1, 1):
        # The slim padded horizontal grab/defroster spars sit on the two dash
        # lobes, separated by the upright switch stack photographed in plate 15.
        p = []
        for y, b, z in [
            (0.040, 0.018, 0.656),
            (0.061, 0.026, 0.676),
            (0.125, 0.035, 0.699),
            (0.24, 0.034, 0.701),
            (0.326, 0.024, 0.678),
            (0.344, 0.016, 0.663),
        ]:
            p.append(
                [
                    (-0.732 - b, sign * y, z),
                    (-0.727, sign * y, z + 0.013),
                    (-0.712 + b, sign * y, z - 0.001),
                    (-0.714 + b, sign * y, z - 0.021),
                    (-0.742 - b, sign * y, z - 0.031),
                ]
            )
        _swept_strip(coll, "Fascia • hollow shaded dash brow", p, m["gloss"])


def centre_controls(coll, m):
    # Narrow inclined switch pedestal alongside the steering wheel.
    centre = Vector((-0.685, -0.008, 0.613))
    up = Vector((-0.32, 0, 0.948))
    normal = Vector((0.948, 0, 0.32))

    def pos(y, z, d=0):
        return centre + Vector((0, y, 0)) + up * z + normal * d

    rings = []
    for z, w in (
        (-0.094, 0.016),
        (-0.084, 0.021),
        (-0.048, 0.024),
        (0.036, 0.026),
        (0.077, 0.029),
        (0.093, 0.019),
    ):
        rings.append(
            [
                pos(y, z, d)
                for y, d in (
                    (-w, -0.023),
                    (-w, 0.00),
                    (-w * 0.72, 0.005),
                    (w * 0.72, 0.005),
                    (w, 0.00),
                    (w, -0.023),
                )
            ]
        )
    _swept_strip(coll, "Fascia • aluminium switch spine", rings, m["frame"])
    for h in (-0.062, -0.031, 0, 0.032, 0.065):
        _disc(
            coll,
            "Fascia • rotary control bezel",
            pos(0, h, 0.006),
            normal,
            0.012 if h < 0.064 else 0.017,
            0.006,
            m["stainless"],
            14,
        )
        _disc(
            coll,
            "Fascia • push rotary control",
            pos(0, h, 0.012),
            normal,
            0.0093 if h < 0.064 else 0.013,
            0.011,
            m["thumb"],
            14,
        )
    _rounded_box(
        coll, "Console • centre tunnel", (-0.371, 0, 0.320), (0.44, 0.06, 0.100), m["frame"], 0.020
    )


def steering_wheel(coll, m):
    centre = Vector((-0.588, -0.205, 0.636))
    normal = Vector((0.967, 0, 0.255))
    up = Vector((-0.255, 0, 0.967))
    lat = Vector((0, 1, 0))

    def fixture(y, z, d=0):
        return centre + lat * y + up * z + normal * d

    _tube(
        coll,
        "Steering • telescopic column",
        (fixture(0, 0, -0.19), fixture(0, 0, -0.14), fixture(0, 0, -0.03)),
        0.022,
        m["frame"],
        12,
        subd=0,
    )
    _disc(
        coll, "Steering • quick release hub", fixture(0, 0, -0.029), normal, 0.031, 0.031, m["stainless"]
    )
    # Compact carbon wheel with two broad hand apertures. Flatten the upper
    # bridge so its closely spaced physical diffuser lenses face the driver.
    outline = (
        (-0.020, 0.086),
        (0.058, 0.085),
        (0.106, 0.078),
        (0.128, 0.064),
        (0.139, 0.039),
        (0.142, 0.003),
        (0.136, -0.044),
        (0.119, -0.074),
        (0.098, -0.082),
        (0.061, -0.084),
        (0.033, -0.080),
        (-0.056, -0.081),
        (-0.097, -0.077),
        (-0.125, -0.064),
        (-0.139, -0.036),
        (-0.142, 0.011),
        (-0.137, 0.042),
        (-0.122, 0.067),
        (-0.092, 0.080),
        (-0.056, 0.086),
    )
    _tube(
        coll,
        "Steering • closed handgrip and top bridge",
        [fixture(y, z) for y, z in outline],
        (0.011, 0.014),
        m["gloss"],
        8,
        True,
    )
    # Across the centre, mould the instrument housing and its two button wings
    # as its own serviceable shell. The side grips remain open above and below.
    net = ShellNet()
    last = None
    for y, lo, hi in (
        (-0.116, -0.017, 0.021),
        (-0.102, -0.025, 0.026),
        (-0.070, -0.024, 0.023),
        (-0.054, -0.052, 0.054),
        (-0.044, -0.061, 0.061),
        (0.044, -0.061, 0.061),
        (0.054, -0.051, 0.053),
        (0.067, -0.025, 0.024),
        (0.100, -0.025, 0.025),
        (0.119, -0.014, 0.022),
    ):
        ring = [
            net.point(fixture(y, z, d))
            for z, d in (
                (lo, -0.020),
                (hi, -0.019),
                (hi, 0.007),
                (hi - 0.004, 0.011),
                (lo + 0.004, 0.011),
                (lo, 0.006),
            )
        ]
        if last is not None:
            net.strip(last, ring, closed=True)
        else:
            net.face(ring)
        last = ring
    net.face(last[::-1])
    net.object(coll, "Steering • button wings and display surround", [m["gloss"]])
    outer = (
        (-0.041, -0.043),
        (-0.041, 0.041),
        (-0.036, 0.049),
        (0.036, 0.049),
        (0.041, 0.042),
        (0.041, -0.043),
        (0.034, -0.049),
        (-0.035, -0.049),
    )
    faces = [[fixture(y, z, d) for y, z in outer] for d in (0.010, 0.012, 0.013)]
    _swept_strip(coll, "Steering • instrument OLED cover", faces, m["display"], 0)
    for sig in (-1, 1):
        for y, z in ((0.086, 0.012), (0.104, 0.004), (0.082, -0.013), (0.061, 0.063), (0.055, -0.062)):
            _disc(
                coll,
                "Steering • sealed thumb switch",
                fixture(sig * y, z, 0.013),
                normal,
                0.0047,
                0.0045,
                m["thumb"],
                10,
            )
        # Recessed titanium shift paddles can be seen through either hand hole.
        sections = []
        for z, w in ((-0.060, 0.007), (-0.048, 0.010), (-0.012, 0.018), (0.037, 0.016), (0.057, 0.007)):
            sections.append(
                [
                    fixture(sig * 0.095 + y, z, d)
                    for y, d in ((-w, -0.023), (-w, -0.019), (w, -0.018), (w, -0.024))
                ]
            )
        _swept_strip(coll, "Steering • shift paddle", sections, m["frame"])
    for i in range(17):
        y = (i - 8) * 0.0063
        _disc(
            coll,
            "Steering • shift-light diffuser",
            fixture(y, 0.087 - 0.0027 * (y / 0.051) ** 2, 0.0088),
            normal,
            0.0019,
            0.0030,
            m["lamp"],
            8,
        )


def cockpit_interior(coll, m):
    passenger_cell(coll, m)
    bucket(coll, m, "driver", -0.213, 0)
    bucket(coll, m, "passenger", 0.213, 0.031)
    centre_controls(coll, m)
    steering_wheel(coll, m)


def face_normal(x, y):
    d = 0.0004
    return (skin_y(x + d, y) - skin_y(x - d, y)).cross(skin_y(x, y + d) - skin_y(x, y - d)).normalized()


def wiper(coll, m):
    def mount(x, y=0, h=0):
        return skin_y(x, y) + face_normal(x, y) * h

    # The low-profile gearbox and spindle mount on the compact rounded cowl.
    pivot = mount(-1.665, 0, 0.005)
    axis = face_normal(-1.665, 0)
    for rad, depth, h, material in (
        (0.0158, 0.004, 0, "seal"),
        (0.009, 0.006, 0.004, "frame"),
        (0.0052, 0.004, 0.0085, "thumb"),
    ):
        _disc(coll, "Wiper • recessed spindle", pivot + axis * h, axis, rad, depth, m[material], 18)
    net = ShellNet()
    center = -1.685
    # A pair of rounded slots masks the park gearing; the tiny rolled land
    # above the plinth follows its compound curvature rather than a flat plate.
    ring = []
    for i in range(24):
        a = PI * 2 * i / 24
        x = center + 0.052 * math.copysign(abs(math.cos(a)) ** 0.44, math.cos(a))
        y = 0.014 * math.copysign(abs(math.sin(a)) ** 0.80, math.sin(a))
        ring.append(net.point(mount(x, y, 0.0013)))
    p0 = net.point(mount(center, 0, 0.0025))
    for i in range(len(ring)):
        net.face((p0, ring[i], ring[(i + 1) % len(ring)]))
    net.object(coll, "Wiper • escutcheon", [m["seal"]], 0)
    arm = []
    for x, off, w, h in [
        (-1.67, -0.002, 0.008, 0.014),
        (-1.64, -0.003, 0.010, 0.015),
        (-1.58, -0.003, 0.008, 0.014),
        (-1.48, -0.001, 0.0057, 0.010),
        (-1.32, 0.001, 0.0046, 0.009),
        (-1.16, 0, 0.0035, 0.010),
        (-1.08, 0, 0.0037, 0.009),
    ]:
        arm.append(
            [
                mount(x, off + yy, h + zz)
                for yy, zz in (
                    (-w, 0),
                    (-0.67 * w, 0.003),
                    (0.67 * w, 0.003),
                    (w, 0),
                    (0.68 * w, -0.003),
                    (-0.68 * w, -0.003),
                )
            ]
        )
    _swept_strip(coll, "Wiper • tapered carbon arm", arm, m["frame"])
    spring = [mount(x, -0.004, 0.0075) for x in (-1.59, -1.54, -1.45, -1.28, -1.13, -1.09)]
    _tube(coll, "Wiper • tension link", spring, 0.00145, m["thumb"], 6, subd=0)
    blade = []
    for x, w in (
        (-1.472, 0.0020),
        (-1.46, 0.0036),
        (-1.38, 0.0041),
        (-1.24, 0.0041),
        (-1.05, 0.0041),
        (-0.90, 0.0041),
        (-0.789, 0.0038),
        (-0.777, 0.0017),
    ):
        blade.append(
            [
                mount(x, y, z)
                for y, z in (
                    (-w, 0.0045),
                    (-w * 0.71, 0.0075),
                    (w * 0.71, 0.0075),
                    (w, 0.0045),
                    (0.0008, 0.0008),
                    (-0.0008, 0.0008),
                )
            ]
        )
    _swept_strip(coll, "Wiper • articulated rubber blade", blade, m["seal"])


def deck_fittings(coll, m):
    # Flush service cap on the left rear upper shoulder of the carbon cover.
    cx, cy = 0.282, -0.310
    net = ShellNet()
    last = None
    for r, h, slot in (
        (1.0, 0.0008, 0),
        (0.981, 0.0020, 0),
        (0.954, 0.0019, 0),
        (0.933, 0.0011, 1),
        (0.908, 0.0022, 1),
        (0.800, 0.0031, 1),
        (0.47, 0.0034, 1),
        (0.20, 0.0036, 1),
    ):
        row = []
        for i in range(34):
            a = 2 * PI * i / 34
            x = cx + 0.068 * r * math.cos(a)
            y = cy + 0.050 * r * math.sin(a)
            p = skin_y(x, y) + face_normal(x, y) * h
            row.append(net.point(p, (x / 0.033, y / 0.033)))
        if last is not None:
            net.strip(last, row, slot, True, reverse=True)
        last = row
    core = net.point(skin_y(cx, cy) + face_normal(cx, cy) * 0.0036)
    for i, v in enumerate(last):
        net.face((v, last[(i + 1) % len(last)], core), 1)
    net.object(coll, "Deck • flush carbon filler cap and seal", [m["seal"], m["carbon"]], 0)
    for side in (-1, 1):
        # The little pull tab occupies the photographed land immediately behind
        # the A post on each door. It is inset in the plane of the door shell.
        spans = []
        for x, w in (
            (-0.596, 0.002),
            (-0.590, 0.0055),
            (-0.576, 0.006),
            (-0.514, 0.0063),
            (-0.501, 0.0044),
            (-0.498, 0.0020),
        ):
            r = 0.658 - 0.50 * (x + 0.59)
            yy = side * r * canopy_join(x)[0]
            spans.append(
                [
                    skin_y(x, yy + y) + face_normal(x, yy + y) * h
                    for y, h in ((-w, 0.0006), (-w, 0.0026), (w, 0.0026), (w, 0.0006))
                ]
            )
        _swept_strip(coll, "Door • flush canopy release", spans, m["frit"])
        for ss in (0.75, 0.925):
            x = screen_header(ss) + pillar_width(ss) * 0.64
            s = side * ss
            p = skin(x, s)
            n = normal(x, s)
            _disc(coll, "Glazing • A-post fastener", p + n * 0.0015, n, 0.00325, 0.0022, m["frame"], 12)


def trim_hardware(coll, m):
    wiper(coll, m)
    deck_fittings(coll, m)
