"""Inspect both formed tubs against the complete surrounding assembly and its wheel travel envelope."""
from pathlib import Path
import sys,json
import bpy,numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
w=Path(__file__).resolve().parent;sys.path.insert(0,str(w/'authoring/model'));import build,check_coachwork
args=sys.argv[sys.argv.index('--')+1:];out=Path(args[0]);make='--rebuild' in args
if make:build.make_asset(True)
dg=bpy.context.evaluated_depsgraph_get();objs=[o for o in bpy.context.scene.objects if o.type=='MESH' and not o.name.startswith('Studio')];tubs=[o for o in objs if o.get('rb17WheelTub')];assert len(tubs)==2
bxs={o.name:np.array([list(o.matrix_world@Vector(p)) for p in o.bound_box]) for o in objs};result={}
def tree(o):
 ob=o.evaluated_get(dg);m=ob.to_mesh()
 try:
  vs=[ob.matrix_world@v.co for v in m.vertices];ff=[list(p.vertices) for p in m.polygons];return BVHTree.FromPolygons(vs,ff),np.array(vs),ff
 finally:ob.to_mesh_clear()
for tub in tubs:
 t,vs,faces=tree(tub);bb=bxs[tub.name];hits={};positions={}
 for ob in objs:
  if ob==tub:continue
  b=bxs[ob.name]
  if not (np.all(bb.max(0)>=b.min(0)) and np.all(bb.min(0)<=b.max(0))):continue
  other,_,_=tree(ob);x=t.overlap(other)
  if x:
   pos=np.array([vs[faces[a]].mean(0) for a,b in x]);hits[ob.name]=len(x);positions[ob.name]={'minimum':pos.min(0).round(4).tolist(),'maximum':pos.max(0).round(4).tolist(),'examples':np.round(pos[::max(1,len(pos)//8)],4).tolist()}
 result[tub.name]={'crossings':hits,'regions':positions,'integrity':check_coachwork.report(tub,dg)};print(tub.name,hits,flush=True)
out.parent.mkdir(exist_ok=True,parents=True);out.write_text(json.dumps(result,indent=2)+'\n')
