"""Check the actual control mesh and subdivided exterior for surface foldovers."""
import bmesh
from mathutils.bvhtree import BVHTree

def inspect(mesh):
    b=bmesh.new()
    try:
        b.from_mesh(mesh);b.faces.ensure_lookup_table();b.normal_update()
        tree=BVHTree.FromBMesh(b)
        verts=[frozenset(f.verts) for f in b.faces]
        crossings=sum(i<j and verts[i].isdisjoint(verts[j]) for i,j in tree.overlap(tree))
        return dict(faces=len(b.faces),quads=sum(len(f.verts)==4 for f in b.faces),
                    boundaryEdges=sum(e.is_boundary for e in b.edges),
                    looseVertices=sum(not v.link_faces for v in b.verts),
                    inconsistentSharedEdges=sum(len(e.link_faces)==2 and not e.is_contiguous for e in b.edges),
                    edgesWithExcessFaces=sum(len(e.link_faces)>2 for e in b.edges),selfIntersections=crossings)
    finally:b.free()

def report(obj,depsgraph):
    ev=obj.evaluated_get(depsgraph);surface=ev.to_mesh()
    try:return {'cage':inspect(obj.data),'subdivisionSurface':inspect(surface)}
    finally:ev.to_mesh_clear()
