"""First-visible surfaces in the radial clearance between the near tyre and its actual trim.

All locations on the physical exported trim are projected after modelling. The
camera, model and reference are read-only. The low forward junction is also
checked at the same fixed source pixels in the old and new exports.
"""
from pathlib import Path
from math import atan2,cos,sin,degrees,radians
import sys,json,hashlib
import bpy,numpy as np
from mathutils import Vector
w=Path(__file__).resolve().parent
args=sys.argv[sys.argv.index('--')+1:];asset,trim_file,dest=map(Path,args)
bpy.ops.wm.read_factory_settings(use_empty=True);bpy.ops.import_scene.gltf(filepath=str(asset))
scene=bpy.context.scene;dg=bpy.context.evaluated_depsgraph_get()
sc=json.loads((w/'authoring/model/cameras.json').read_text());cam=sc['views']['profile'];W,H=cam['originalPixels'];sw,sh=sc['frame']
o=np.array(cam['eye']);b=np.array(cam['target'])-o;b/=np.linalg.norm(b);right=np.cross(b,cam['up']);right/=np.linalg.norm(right);up=np.cross(right,b);f,cx,cy=cam['lens']
def project(p):
 v=p-o;z=v@b
 return [float((cx+f*(v@right)/z)*W/sw),float((cy-f*(v@up)/z)*H/sh)]
def hit(x,y):
 d=Vector(b+right*(x*sw/W-cx)/f-up*(y*sh/H-cy)/f).normalized();p=Vector(o)
 for _ in range(16):
  flag,h,n,i,ob,_=scene.ray_cast(dg,p,d,distance=65)
  if not flag:return {'side':'environment'}
  m=ob.data.materials[ob.data.polygons[i].material_index]
  if n.dot(d)<0 or not m.use_backface_culling:
   return {'side':'near' if h.y<-.15 else 'far' if h.y>.15 else 'centre','part':ob.name,'material':m.name,'y':round(h.y,5)}
  p=h+.0001*d
 raise ValueError('excessive transparency')
curve=np.array(json.loads(trim_file.read_text())['trim']['Front']['trim'])
axle=-1.575;z0=.348
phi=np.arctan2(curve[:,2]-z0,curve[:,0]-axle);phi=np.where((phi<0)&(curve[:,0]<axle),phi+2*np.pi,phi)
radius=np.hypot(curve[:,2]-z0,curve[:,0]-axle)
region=(phi>=radians(-7))&(phi<=radians(198))&(radius<.445)&(radius>.352)
a=np.argsort(phi[region]);angles=phi[region][a];rs=radius[region][a];ys=curve[region,1][a]
readings=[];summary={}
for deg in range(-6,199):
 t=radians(deg);r=np.interp(t,angles,rs);y=np.interp(t,angles,ys)
 for fraction in (.12,.28,.55,.80,.94):
  rho=.348+(r-.348)*fraction
  p=np.array([axle+rho*cos(t),y,z0+rho*sin(t)])
  pix=project(p);out=hit(*pix);readings.append({'angle':deg,'clearanceFraction':fraction,'pixel':pix,**out})
  key=' / '.join([out['side'],out.get('part','')]);summary[key]=summary.get(key,0)+1
positions=[(2375,4380),(2360,4412),(2375,4450),(2385,4480),(2375,4510),(2410,4590),(2435,4440),(2450,4270),(2210,4500),(2070,4410),(2310,4275),(2390,4290),(2390,4400)]
result={'sourceGLBSHA256':hashlib.sha256(asset.read_bytes()).hexdigest(),'plate':cam['plate'],'originalPixels':[W,H],'originalReviewPixels':{str(list(p)):hit(*p) for p in positions},'continuousClearance':{'counts':summary,'locations':readings}}
dest.write_text(json.dumps(result,indent=2)+'\n');print('VISIBLE',summary,flush=True)
