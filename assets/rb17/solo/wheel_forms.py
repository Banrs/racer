"""Circular wheelhouse tools, turned edge profiles and spun carbon liners, in vehicle space."""

import json
from pathlib import Path

import bpy
import bmesh
import numpy as np
from scipy.interpolate import PchipInterpolator

DATA = json.loads(Path(__file__).with_name("wheel-openings.json").read_text())


def ease(t):
    u = np.clip(t, 0.0, 1.0)
    return u**3 * (10.0 - 15.0 * u + 6.0 * u * u)


class WheelOpening:
    def __init__(self, axle):
        spec = DATA[axle]
        self.centre = np.asarray(spec["centreXZMetres"])
        self.radius = spec["radiusMetres"]
        self.roll = spec["outerHemRollMM"] * 0.001
        self.angles = spec["wheelFollowingAnglesDeg"]

    def circular(self, degrees):
        a = np.radians(degrees)
        return self.centre + self.radius * np.stack((np.cos(a), np.sin(a)), axis=-1)


class WheelShoulder:
    """An untrimmed transverse section, tangent to the rolled wheel opening."""

    @staticmethod
    def lateral(datum, edge, breadth):
        extra = max(0.0, breadth - edge)
        skew = extra + np.sqrt(2.0 * max(0.0, breadth - datum) * extra)
        centre = datum - skew
        return centre, edge - centre, skew

    @staticmethod
    def angle(y, centre, span, skew):
        return np.arcsin(
            np.clip((y - centre) / np.hypot(span, skew), -1.0, 1.0)
        ) - np.arctan2(skew, span)

    def __init__(self, datum, rim, breadth, roll, exponent):
        self.datum, self.rim, self.roll, self.exponent = datum, rim, roll, exponent
        radial = datum - rim
        radial[1] = 0.0
        self.radial = radial / np.linalg.norm(radial)
        self.contact = np.pi / 2
        for _ in range(3):
            end = self.hem(self.contact)
            self.section = self.lateral(datum[1], end[1], breadth)
            depth = np.linalg.norm((datum - end)[[0, 2]])
            self.contact = np.arctan2(depth * exponent, -self.section[2])
        self.end = self.hem(self.contact)

    def hem(self, phi):
        return self.rim + self.roll * (
            np.array([0, np.sin(phi), 0]) + (1.0 + np.cos(phi)) * self.radial
        )

    def trimmed_at(self, y):
        return self.angle(y, *self.section)

    def point(self, angle):
        centre, span, skew = self.section
        frac = 1.0 - (1.0 - np.cos(angle)) ** self.exponent
        point = self.end + (self.datum - self.end) * frac
        point[1] = centre + span * np.sin(angle) + skew * np.cos(angle)
        return point


def quad_mesh(name, vertices, faces, materials):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(np.asarray(vertices).reshape(-1, 3).tolist(), [], faces)
    for mat in materials:
        mesh.materials.append(mat)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(mesh)
    bm.free()
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    mesh.update()
    return mesh


def new_quad_skin(obj, vertices, faces, name):
    old = obj.data
    mesh = quad_mesh(name, vertices, faces, old.materials)
    obj.data = mesh
    if not old.users:
        bpy.data.meshes.remove(old)
    return mesh


def laminate_faces(count, width):
    faces = [
        (
            i * width + j,
            i * width + (j + 1) % width,
            (i + 1) * width + (j + 1) % width,
            (i + 1) * width + j,
        )
        for i in range(count - 1)
        for j in range(width)
    ]
    for row in (0, (count - 1) * width):
        faces.extend(
            (row + j, row + j + 1, row + width - 2 - j, row + width - 1 - j)
            for j in range(width // 2 - 1)
        )
    return faces


def liners(objects):
    for obj in objects:
        front = "formed carbon front wheel tub" in obj.name
        if not front and "rear wheelhouse liner" not in obj.name:
            continue
        axle = "front" if front else "rear"
        tool = WheelOpening(axle)
        spec = DATA[axle]
        left = obj.name.startswith(("L |", "Left "))
        sign = -1.0 if left else 1.0
        # A fixed casing section, spun on its own axis. The outer lip is the same
        # wheel-opening cylinder as the body with the installation clearance added.
        section = np.asarray(spec["linerSectionBreadthRadiusMM"]) * 0.001
        gauge = spec["linerSkinGaugeMM"] * 0.001
        tangent = np.gradient(section, axis=0)
        normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        back = section + gauge * normal
        contour = np.vstack((section, back[::-1]))
        angles = np.linspace(*spec["linerAngleRangeDeg"], spec["linerAngularStations"])
        a = np.radians(angles)[:, None]
        rr = contour[None, :, 1]
        fit = np.array(spec["linerOuterSeatAngleAndBreadthM"])
        seat = PchipInterpolator(fit[:, 0], fit[:, 1])(angles)
        # The mouth follows the installed backing of the wheel-side lip. The
        # centre and radius of the spun tub stay fixed through the entire arc.
        share = ease((contour[:, 0] - 0.84) / (section[-1, 0] - 0.84))
        yy = sign * (
            contour[None, :, 0] + (seat - section[-1, 0])[:, None] * share[None, :]
        )
        points = np.stack(
            (tool.centre[0] + rr * np.cos(a), yy, tool.centre[1] + rr * np.sin(a)),
            axis=-1,
        )
        new_quad_skin(
            obj,
            points,
            laminate_faces(len(a), len(contour)),
            axle.title() + " wheelhouse · spun laminate",
        )


def revolve(obj, spec):
    segments = spec["segments"]
    p = np.array(spec["radiusAndAxialMetres"])
    phi = np.arange(segments) * 2 * np.pi / segments
    vertices = np.stack(
        (
            p[:, 0, None] * np.cos(phi),
            np.broadcast_to(p[:, 1, None], (len(p), segments)),
            p[:, 0, None] * np.sin(phi),
        ),
        axis=-1,
    ).reshape(-1, 3)
    road = spec["roadHeightM"]
    if road is not None:
        transform = np.asarray(obj.matrix_world)
        h = vertices @ transform[2, :3] + transform[2, 3] - road
        blend = spec["contactBlendMM"] * 0.001
        t = np.clip(h / blend, 0.0, 1.0)
        footprint = blend * t**3 * (6.0 - 8.0 * t + 3.0 * t * t)
        vertices[:, 2] += (np.where(h < blend, footprint, h) - h) / transform[2, 2]
    grid = np.arange(len(vertices)).reshape(len(p), segments)
    faces = np.stack(
        (
            grid,
            np.roll(grid, -1, axis=1),
            np.roll(np.roll(grid, -1, axis=0), -1, axis=1),
            np.roll(grid, -1, axis=0),
        ),
        axis=-1,
    ).reshape(-1, 4)
    return quad_mesh(
        obj.data.name + " · revolved", vertices, faces.tolist(), [obj.data.materials[0]]
    )


def wheels():
    forms = json.loads(Path(__file__).with_name("wheel-sections.json").read_text())
    objects = list(bpy.context.scene.objects)
    for key, spec in forms.items():
        axle = "Front" if key.startswith("front") else "Rear"
        prefix = (
            "Michelin competition slick"
            if key.endswith("Tyre")
            else "Wheel barrel and polished bead"
        )
        pair = sorted(
            (o for o in objects if o.name.startswith(prefix) and axle in o.name),
            key=lambda o: o.name,
        )
        if len(pair) != 2 or pair[0].data != pair[1].data:
            raise ValueError(f"Expected two installed instances of {key}")
        old = pair[0].data
        mesh = revolve(pair[0], spec)
        for obj in pair:
            obj.data = mesh
            obj["rb17RevolutionSegments"] = spec["segments"]
        if not old.users:
            bpy.data.meshes.remove(old)
