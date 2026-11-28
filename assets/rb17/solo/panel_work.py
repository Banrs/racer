"""Structured remeshing of a bounded region of the same vehicle mould."""

import bmesh
import numpy as np


class Panel:
    def __init__(self, bm, sign, u0, u1, v0, v1):
        lu = bm.verts.layers.int["StationU"]
        lv = bm.verts.layers.int["CourseV"]
        chart = {
            (v[lu] - 1, v[lv] - 1): v
            for v in bm.verts
            if v.co.y * sign > 0 and u0 <= v[lu] - 1 <= u1 and v0 <= v[lv] - 1 <= v1
        }
        self.bm = bm
        self.u = np.arange(u0, u1 + 1)
        self.v = np.arange(v0, v1 + 1)
        self.grid = [[chart[(u, v)] for v in self.v] for u in self.u]
        self.p = np.array([[v.co[:] for v in row] for row in self.grid])
        self.gridset = set(chart.values())
        faces = {
            f
            for vertex in chart.values()
            for f in vertex.link_faces
            if all(v in self.gridset for v in f.verts)
        }
        if len(faces) != (u1 - u0) * (v1 - v0):
            raise ValueError("The requested parent section crosses an existing opening")
        self.material = self.grid[1][1].link_faces[0].material_index
        self.oldfaces = faces
        self.sign = sign

    def remove_old(self):
        bmesh.ops.delete(self.bm, geom=list(self.oldfaces), context="FACES_ONLY")

    def clear_unused(self):
        for vertex in self.gridset:
            if vertex.is_valid and not vertex.link_faces:
                self.bm.verts.remove(vertex)
        for edge in list(self.bm.edges):
            if not edge.link_faces:
                self.bm.edges.remove(edge)

    def vertex(self, p):
        return self.bm.verts.new(p)

    def face(self, ring, material=None):
        f = self.bm.faces.new(ring)
        f.smooth = True
        f.material_index = self.material if material is None else material
        return f

    def connect(self, coarse, fine):
        # Two quadrangles convert one tangential bay into three. Poles live
        # on the outer transition courses, clear of all rolled profiles.
        for i, (a, b) in enumerate(zip(coarse, coarse[1:])):
            w, x, y, z = fine[3 * i : 3 * i + 4]
            if i % 2:
                self.face([a, b, z, y])
                self.face([a, y, x, w])
            else:
                self.face([a, b, x, w])
                self.face([b, z, y, x])


def edit(body, work):
    bm = bmesh.new()
    bm.from_mesh(body.data)
    for hand in (-1, 1):
        work(bm, hand)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(body.data)
    bm.free()
    body.data.update()


def stations(parent):
    return np.interp(
        np.arange(3 * (len(parent) - 1) + 1) / 3, np.arange(len(parent)), parent
    )
