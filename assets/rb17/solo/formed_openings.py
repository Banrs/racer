"""Pierce the wheelhouse and roof-intake pressings in their existing quad skins."""

import json
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from scipy.optimize import isotonic_regression


class Mouth:
    def __init__(self, spec, hand, scoop):
        endpoints = np.array(spec["lipEndsXYm"]) * [1, hand]
        self.start, end = endpoints
        self.length = np.linalg.norm(end - self.start)
        self.along = (end - self.start) / self.length
        self.across = hand * np.array([self.along[1], -self.along[0]])
        self.width = spec["mouthWidthM"]
        self.sweep = -self.length * (.135 if scoop else .10)
        self.lift = self.width * (.34 if scoop else .42)
        self.depth = self.width * (1.55 if scoop else 1.25)

    def offset(self, u):
        return self.sweep * np.sin(np.pi * np.clip(u, 0, 1))

    def point(self, u, v):
        return self.start + (u * self.length) * self.along + (v + self.offset(u)) * self.across

    def chart(self, xy):
        delta = xy - self.start
        u = np.dot(delta, self.along) / self.length
        return np.array([u, np.dot(delta, self.across) - self.offset(u)])

    def rim(self, theta):
        c = np.cos(theta)
        return np.array([.5 + .5*c, self.width * .5*np.sin(theta) * (.95 + .20*c)])


def at(tree, xy):
    pos, normal, face, _ = tree.ray_cast(Vector((float(xy[0]), float(xy[1]), 2.0)), Vector((0, 0, -1)))
    if pos is None:
        raise ValueError(f"Outside the panel at {xy}")
    if normal.z < 0:
        normal = -normal
    return np.array(pos), np.array(normal), face


def perimeter(faces):
    edges = {e for f in faces for e in f.edges if sum(n in faces for n in e.link_faces) == 1}
    neighbors = {}
    for edge in edges:
        a, b = edge.verts
        neighbors.setdefault(a, []).append(b)
        neighbors.setdefault(b, []).append(a)
    if any(len(n) != 2 for n in neighbors.values()):
        raise ValueError("The pressing crosses a disconnected panel boundary")
    a = min(neighbors, key=lambda v: v.index)
    ring = [a]
    b = neighbors[a][0]
    while b != ring[0]:
        ring.append(b)
        c, d = neighbors[b]
        a, b = b, d if c == a else c
    if len(ring) != len(neighbors):
        raise ValueError("The lip overlaps an existing piercing")
    return ring


def cut(bm, guide, tool, material, lining):
    bm.verts.index_update()
    bm.faces.ensure_lookup_table()
    bm.faces.index_update()
    stock = BVHTree.FromBMesh(bm)
    # A connected patch of the original skin encloses the stamping tool.
    clearance = max(.0028, .50*tool.width)
    chosen = set()
    for u in np.linspace(-clearance/tool.length, 1 + clearance/tool.length, 53):
        for h in np.linspace(-.5*tool.width-clearance, .5*tool.width+clearance, 11):
            xy = tool.point(u, h)
            point, normal, face, _ = stock.ray_cast(Vector((*xy, 2.0)), Vector((0, 0, -1)))
            if point is not None and normal.z > .10:
                chosen.add(bm.faces[face])
    middle = tool.point(.5, 0.)
    seed = min(chosen, key=lambda f: np.linalg.norm(np.array(f.calc_center_median())[:2]-middle))
    patch, pending = {seed}, [seed]
    while pending:
        face = pending.pop()
        for edge in face.edges:
            for other in edge.link_faces:
                if other in chosen and other not in patch:
                    patch.add(other)
                    pending.append(other)
    chosen = patch
    for _ in range(5):
        boundary = [e for f in chosen for e in f.edges if sum(n in chosen for n in e.link_faces)==1]
        vertices = {v for e in boundary for v in e.verts}
        corners = [v for v in vertices if sum(e in boundary for e in v.link_edges)>2]
        if not corners:
            break
        for v in corners:
            candidates = [f for f in v.link_faces if f not in chosen and f.normal.z>.06]
            if candidates:
                chosen.add(min(candidates,key=lambda f: np.linalg.norm(np.array(f.calc_center_median())[:2]-middle)))
    outer = perimeter(chosen)
    uv = np.array([tool.chart(np.array(v.co)[:2]) for v in outer])
    area = np.sum(uv[:,0]*np.roll(uv[:,1], -1) - uv[:,1]*np.roll(uv[:,0], -1))
    if area < 0:
        outer.reverse()
        uv = uv[::-1]
    # Traverse the boundary in the two-dimensional coordinates of the die.
    # Spacing by length keeps its narrow ends ordered on nonrectangular stock.
    extent = np.array([.5, max(.012, 1.6*tool.width)])
    direction = (uv - [.5, 0]) / extent
    start = int(np.argmin(abs(np.arctan2(direction[:,1], direction[:,0]))))
    outer = outer[start:] + outer[:start]
    uv = np.roll(uv, -start, axis=0)
    area_xy = uv / extent
    segments = np.linalg.norm(np.roll(area_xy, -1, axis=0) - area_xy, axis=1)
    divisions = 3 if len(outer) < 24 else 1
    skin, corrections = [], []
    for i, a in enumerate(outer):
        b = outer[(i+1)%len(outer)]
        for k in range(divisions):
            t = k / divisions
            control = (1-t)*np.array(a.co) + t*np.array(b.co)
            skin.append(tool.chart(control[:2]))
            origin = Vector((*control[:2],2.))
            surface = guide.ray_cast(origin,Vector((0,0,-1)))[0]
            corrections.append(0. if surface is None else np.clip(control[2]-surface.z,-.014,.014))
    skin = np.asarray(skin)
    rays = (skin-[.5,0])/extent
    raw = np.unwrap(np.arctan2(rays[:,1],rays[:,0]))
    perimeter_length = np.linalg.norm(np.roll(rays,-1,axis=0)-rays,axis=1)
    fractions = np.r_[0.,np.cumsum(perimeter_length[:-1])]/perimeter_length.sum()
    # Each edge approaches the matching lip along a radial line in the die.
    # On re-entrant corners the angular order remains strictly increasing.
    winding = np.r_[raw-2*np.pi,raw,raw+2*np.pi]
    fair = isotonic_regression(winding).x[len(raw):2*len(raw)]
    angles = .94*fair + .06*(raw[0]+2*np.pi*fractions)
    rim = np.array([tool.rim(t) for t in angles])
    raised = tool.lift * np.maximum(0., np.sin(angles))**1.5
    inner = {v for face in chosen for v in face.verts} - set(outer)
    bmesh.ops.delete(bm, geom=list(chosen), context='FACES_ONLY')
    for v in inner:
        if v.is_valid and not v.link_faces:
            bm.verts.remove(v)

    def face(points, slot):
        f = bm.faces.new(points)
        f.smooth = True
        f.material_index = slot

    prev = outer
    for index, f in enumerate((.43, .80, .967, 1.0)):
        row = []
        for j, (u, v) in enumerate((1-f)*skin + f*rim):
            p, n, _ = at(guide, tool.point(u, v))
            p[2] += corrections[j] * (1-f)**2
            row.append(bm.verts.new(p + n * raised[j] * f**2))
        if index == 0 and divisions == 3:
            for i, a in enumerate(prev):
                b = prev[(i+1)%len(prev)]
                q = [row[(3*i+k)%len(row)] for k in range(4)]
                face([a,b,q[3],q[2]], material)
                face([a,q[2],q[1],q[0]], material)
        else:
            for i, a in enumerate(prev):
                j = (i+1)%len(prev)
                face([a,prev[j],row[j],row[i]],material)
        prev = row
    lip = np.asarray([v.co[:] for v in prev])
    for gauge, tuck in ((.00065, .0001),(.0017,.0006),(tool.depth,.0014)):
        row = []
        for i, (u, v) in enumerate(rim):
            _, n, _ = at(guide, tool.point(u, v))
            # A rolled composite return leaves the throat open underneath.
            wall = tool.across * tuck * np.sin(angles[i])
            row.append(bm.verts.new(lip[i] + np.r_[wall, 0] - gauge*n))
        for i, a in enumerate(prev):
            j = (i+1)%len(prev)
            face([a,prev[j],row[j],row[i]], material if gauge < .001 else lining)
        prev = row


def stamp(obj, banks, lining):
    bpy.context.view_layer.update()
    guide = BVHTree.FromObject(obj,bpy.context.evaluated_depsgraph_get())
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    for specs, scoop in banks:
        for hand in (-1,1):
            for spec in specs:
                try:
                    cut(bm,guide,Mouth(spec,hand,scoop),0,lining)
                except (ValueError, IndexError) as error:
                    raise ValueError(f"Opening at {spec['lipEndsXYm']} on {obj.name}: {error}") from error
    for e in list(bm.edges):
        if not e.link_faces:
            bm.edges.remove(e)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def install(body, scoop):
    data = json.loads(Path(__file__).with_name("upper-openings.json").read_text())
    stamp(body, [(data["frontCrown"], False), (data["rearCrown"], False)], 1)
    stamp(scoop, [(data["scoop"], True)], 1 if len(scoop.data.materials)>1 else 0)
