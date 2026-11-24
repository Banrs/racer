"""Compare the complete front arch of the installed model with the native side photograph."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d,map_coordinates
Image.MAX_IMAGE_PIXELS=None
root=Path(__file__).resolve().parent
params=argparse.ArgumentParser(description=__doc__)
params.add_argument('trim',type=Path)
params.add_argument('photograph',type=Path,help='Unscaled Top Gear final-design photograph 004')
params.add_argument('output',type=Path)
args=params.parse_args()
p=args.photograph
rig=json.loads((root/'cameras.json').read_text())['views']['profile']
size=np.array(rig['originalPixels'])
with Image.open(p) as original:
    if tuple(size)!=original.size:raise ValueError(f'Expected source photograph size {tuple(size)}')
eye=np.asarray(rig['eye']);look=np.asarray(rig['target'])-eye;look/=np.linalg.norm(look)
right=np.cross(look,rig['up']);right/=np.linalg.norm(right);up=np.cross(right,look);f,cx,cy=rig['lens']
def project(xyz):
 q=xyz-eye
 return np.stack((f*(q@right)/(q@look)+cx,cy-f*(q@up)/(q@look)),axis=-1)*(size/[1600,900])
centre=np.array([-1.575,-1.,.348]);angles=np.linspace(0.,196.,393)
radii=np.arange(.345,.447,.0003);phi=np.deg2rad(angles);directions=np.stack((np.cos(phi),0.*phi,np.sin(phi)),-1)
pixel=project(centre+radii[:,None,None]*directions[None])
x0,y0=np.floor(pixel.reshape(-1,2).min(0)-10).astype(int);x1,y1=np.ceil(pixel.reshape(-1,2).max(0)+10).astype(int)
with Image.open(p) as frame: photograph=frame.crop((x0,y0,x1+1,y1+1)).convert('RGB')
light=np.asarray(photograph,float)@np.array([.22,.69,.09])
samples=map_coordinates(light,(pixel[:,:,1]-y0,pixel[:,:,0]-x0),order=1)
smooth=gaussian_filter1d(samples,1.7,axis=0)
jump=np.pad(smooth[20:]-smooth[:-20],((10,10),(0,0)))
slope=np.gradient(smooth,axis=0);score=.64*np.maximum(jump,0)+1.8*np.maximum(slope,0)
# Across a half degree the outer paint boundary moves continuously. A wide,
# photographic start band identifies it independently of the model curve.
prev=np.where((radii>.39)&(radii<.427),0.,-1e9);parents=[]
deltas=np.arange(-4,5)
for col in score.T:
 paths=np.full((len(deltas),len(radii)),-1e9)
 for i,di in enumerate(deltas):
  if di<0:paths[i,:di]=prev[-di:]
  elif di>0:paths[i,di:]=prev[:-di]
  else:paths[i]=prev
  paths[i]-=.28*di*di
 best=paths.argmax(axis=0);parents.append(deltas[best]);prev=paths.max(axis=0)+np.minimum(col,100.)
idx=int(np.argmax(prev));trace=[]
for parent in parents[::-1]:trace.append(idx);idx-=int(parent[idx])
trace=np.array(trace[::-1]);radius=radii[trace];contrast=jump[trace,np.arange(len(angles))]
geometry=json.loads(args.trim.read_text())
trim=np.asarray(geometry['trim']['Front']['trim'])
# Project the actual surface lip onto the comparison plane through the camera.
# The angular survey compares a pixel direction, independent of fender width.
t=(centre[1]-eye[1])/(trim[:,1]-eye[1]);corners=(eye+t[:,None]*(trim-eye)-centre)[:,[0,2]]
def cross(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
starts,delta=corners[:-1],np.diff(corners,axis=0);projected=[]
for ray in directions[:,[0,2]]:
 den=cross(ray,delta);valid=abs(den)>1e-10
 vr=np.divide(cross(starts,delta),den,out=np.full(len(den),np.inf),where=valid)
 st=np.divide(cross(starts,ray),den,out=np.full(len(den),np.inf),where=valid)
 hit=(vr>0)&(st>=0)&(st<=1)
 projected.append(min(vr[hit]) if np.any(hit) else np.nan)
cad=np.array(projected);obs=project(centre+radius[:,None]*directions);calc=project(centre+cad[:,None]*directions)
good=(contrast>19)&np.isfinite(cad)
img=photograph.copy();d=ImageDraw.Draw(img)
for series,color in [(obs,(91,246,150)),(calc,(249,106,56))]:
 for a,b in zip(series[:-1],series[1:]):
  if np.isfinite([*a,*b]).all():d.line([tuple(a-[x0,y0]),tuple(b-[x0,y0])],fill=color,width=4)
img.thumbnail((810,460));img.save(args.output.with_suffix('.jpg'),quality=95)
def metric(mask):
 mask=mask&good
 return {'samples':int(mask.sum()),'medianAbsoluteNativePixels':round(float(np.median(np.linalg.norm(calc[mask]-obs[mask],axis=1))),2),'medianSignedMM':round(float(1000*np.median(cad[mask]-radius[mask])),2),'p90AbsoluteMM':round(float(1000*np.quantile(abs(cad[mask]-radius[mask]),.90)),2)}
report={'sourceGLBSHA256':geometry['sourceGLBSHA256'],'sourcePhotographSHA256':hashlib.sha256(p.read_bytes()).hexdigest(),'originalPixels':size.tolist(),'method':'Follow the first continuous positive paint edge in the native side elevation, from its rearward horizontal sector to its lower forward heel. The rim and wheelbase register the camera. Separately project the installed subdivision trim around the wheel.','all':metric(angles>=0),'upperFore':metric((angles>=85)&(angles<150)),'leadingSector':metric((angles>=150)&(angles<=196)),'aftSector':metric((angles>=0)&(angles<65)),'photo_and_surface':[[round(float(a),2),round(float(b)*1000,2),round(float(c)*1000,2) if np.isfinite(c) else None,round(float(j),1)] for a,b,c,j in zip(angles,radius,cad,contrast)]}
args.output.write_text(json.dumps(report,indent=2)+'\n')
print({k:v for k,v in report.items() if k in ('all','upperFore','leadingSector','aftSector')})
