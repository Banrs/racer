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


def new_quad_skin(obj, vertices, faces, name):
    old = obj.data
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(np.asarray(vertices).reshape(-1, 3).tolist(), [], faces)
    for mat in old.materials:
        mesh.materials.append(mat)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(mesh)
    bm.free()
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    mesh.update()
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
