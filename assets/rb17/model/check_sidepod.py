"""Audit the formed side mould, its carbon returns, and its installed interfaces."""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
import hashlib
import json
import sys

import bpy
from mathutils.bvhtree import BVHTree

sys.path.insert(0,str(Path(__file__).resolve().parent))
from check_coachwork import report


def geometry(obj,graph):
    evaluated=obj.evaluated_get(graph)
    mesh=evaluated.to_mesh()
    try:
        xyz=[evaluated.matrix_world@v.co for v in mesh.vertices]
        faces=[tuple(poly.vertices) for poly in mesh.polygons]
        shared=[[xyz[i] for i in q] for q in faces]
        centres=[sum((xyz[i] for i in q),xyz[q[0]]*0)/len(q) for q in faces]
        return BVHTree.FromPolygons(xyz,faces),shared,centres
    finally:
        evaluated.to_mesh_clear()


def crossings(a,b):
    va,fa,ca=a
    vb,fb,cb=b
    # Separate parts share the tessellated cut edge. Compare the actual 3D
    # distance so opposite rounding decisions cannot flag a common vertex.
    tolerance_squared=(2.e-6)**2
    pairs=[(i,j) for i,j in va.overlap(vb)
           if not any((p-q).length_squared<tolerance_squared for p in fa[i] for q in fb[j])]
    ranges=[]
    if pairs:
        centres=[(ca[i]+cb[j])*.5 for i,j in pairs]
        ranges=[(min(p[k] for p in centres),max(p[k] for p in centres)) for k in range(3)]
    return {'count':len(pairs),'bounds':ranges}


def audit(path):
    graph=bpy.context.evaluated_depsgraph_get()
    shell=next(o for o in bpy.data.objects if o.name.startswith('Coachwork • faired'))
    mould=geometry(shell,graph)
    results={};pairs={};mounts={};errors=[]
    for side in ('L','R'):
        names=['Sidepod • formed louvres and bifurcated housing ','Sidepod aperture laminate returns ','Inner carbon duct laminate ']
        pieces=[bpy.data.objects[n+side] for n in names]
        shapes=[geometry(ob,graph) for ob in pieces]
        for ob,geom in zip(pieces,shapes):
            results[ob.name]=report(ob,graph)
            for stage,stats in results[ob.name].items():
                for condition in ('looseVertices','inconsistentSharedEdges','edgesWithExcessFaces','selfIntersections'):
                    if stats[condition]:errors.append((ob.name,stage,condition,stats[condition]))
            mounts[ob.name]=crossings(geom,mould)
            if mounts[ob.name]['count']:
                errors.append((ob.name,'clamshell interference',mounts[ob.name]['count']))
        for i,j in combinations(range(3),2):
            key=pieces[i].name+' / '+pieces[j].name
            pairs[key]=crossings(shapes[i],shapes[j])
            if pairs[key]['count']:errors.append((key,'installed intersections',pairs[key]['count']))
        cuts=[g.name for g in pieces[0].vertex_groups if g.name.startswith('Tool edge')]
        if len(cuts)!=8:errors.append((side,'aperture groups',cuts))
    data={'sourceGLBSHA256':bpy.context.scene['DistributedGLBSHA256'],'pieces':results,
          'internalCrossings':pairs,'clamshellInterfaces':mounts,'failures':errors}
    path.write_text(json.dumps(data,indent=2)+'\n')
    print('Cassette audit',json.dumps({'internal':[(k,v['count']) for k,v in pairs.items()],
                                      'interfaces':[(k,v['count']) for k,v in mounts.items()],'errors':errors}),flush=True)
    return data


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    result=audit(args.output)
    if result['failures']:
        raise ValueError('Side mould or laminate return interference')
