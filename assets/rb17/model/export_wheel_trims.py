"""Read continuous trim edges from the installed Catmull–Clark surface."""
from pathlib import Path
import json,sys
import bpy,numpy as np
from mathutils import Vector
args=sys.argv[sys.argv.index('--')+1:];out=Path(args[0]);out.parent.mkdir(exist_ok=True,parents=True)
ob=next(o for o in bpy.context.scene.objects if o.name.startswith('Coachwork • faired'));dg=bpy.context.evaluated_depsgraph_get()
ev=ob.evaluated_get(dg);m=ev.data;names=ob['rb17MouldRegions'].split('|');att=m.attributes['Mould region']
v=np.array([(ob.matrix_world@v.co)[:] for v in m.vertices]);adj={}
for f in m.polygons:
    reg=names[att.data[f.index].value]
    for k in f.edge_keys:adj.setdefault(k,set()).add(reg)
edges={}
for axle in ('Front','Rear'):
    ids=[e for e,regions in adj.items() if {axle+' arch',axle+' arch return'}<=regions and all(v[j][1]<0 for j in e)]
    endpoints=[tuple(v[i]) for a in ids for i in a]
    curves={}
    for i,j in ids:curves.setdefault(i,[]).append(j);curves.setdefault(j,[]).append(i)
    start=next((i for i,n in curves.items() if len(n)==1),next(iter(curves)))
    chain=[start];seen=set()
    while len(seen)<len(ids):
        i=chain[-1];nx=next((j for j in curves[i] if tuple(sorted((i,j))) not in seen),None)
        if nx is None:break
        seen.add(tuple(sorted((i,nx))));chain.append(nx)
    edges[axle]={'trim':v[chain].tolist(),'captured':len(chain)-1,'installedEdges':len(ids)}
    print(axle,len(ids),'ordered',len(chain)-1,flush=True)
report={'sourceGLBSHA256':bpy.context.scene.get('DistributedGLBSHA256','construction'),'trim':edges}
out.write_text(json.dumps(report,indent=2)+'\n')
