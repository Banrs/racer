"""Check fitting clearance around the closed, installed wheel fence and paint."""
from pathlib import Path
import json,sys
import bpy,numpy as np
from mathutils.bvhtree import BVHTree
args=sys.argv[sys.argv.index('--')+1:];out=Path(args[0]);dg=bpy.context.evaluated_depsgraph_get();objects=bpy.context.scene.objects
wing=next(o for o in objects if 'rolled toes' in o.name);body=next(o for o in objects if o.name.startswith('Coachwork • faired'))
def surface(ob):
 m=ob.evaluated_get(dg).data;verts=[ob.matrix_world@v.co for v in m.vertices];faces=[list(f.vertices) for f in m.polygons];return verts,faces,BVHTree.FromPolygons(verts,faces)
wv,wf,wt=surface(wing);bv,bf,bt=surface(body);counts={};result={}
for side,name in ((-1,'L'),(1,'R')):
 distances=[]
 for pts,faces,other in [(wv,wf,bt),(bv,bf,wt)]:
  extra=[sum((pts[i] for i in f),pts[f[0]].copy()*0)/len(f)for f in faces if all(side*pts[i].y>.91 and -2.30<pts[i].x<-1.88 and .102<pts[i].z<.31 for i in f)]
  for p in [*pts,*extra]:
   if not(side*p.y>.91 and -2.30<p.x<-1.88 and .102<p.z<.31):continue
   nearest,normal,face,distance=other.find_nearest(p);distances.append((distance,list(p),list(nearest)))
 item=min(distances,key=lambda r:r[0]);result[name]={'samples':len(distances),'smallestVertexOrFaceCentreClearanceMM':1000*item[0],'positionsMetres':item[1:]}
 assert item[0]>.001
crossings=len(wt.overlap(bt));assert not crossings
r={'sourceGLBSHA256':bpy.context.scene['DistributedGLBSHA256'],'intersectingPolygons':crossings,'sides':result,'method':'Exact BVH intersection of the evaluated mainplane and clamshell, followed by bidirectional vertex and face-centre distances to the opposite triangles in the wheel-fence region.'};out.write_text(json.dumps(r,indent=2)+'\n');print(r)
