"""Project returns into overlapping survey tiles for the verge and roadside.

The lane surface is solved separately using the ungridded returns. This map
provides surrounding terrain heights, low vertical faces, roofs and trees.
"""
from functools import lru_cache
import sys
import numpy as np
import cv2
from scipy.ndimage import distance_transform_edt
from sources import SURVEY, RAW, covering_tiles
from points import load, split, SIZE
from cloud import ARENA, corridor
from route import guide

GRID = .5
MARGIN = 6
COUNT = int(SIZE/GRID)
R = int(MARGIN/GRID)
DIM = COUNT+R*2
LOCATION = SURVEY/'relief'
Z, LOW, HIGH, RETURN, GAP = range(5)


def square(country,x,y,margin=6):
    step = 50 if country=='be' else SIZE
    for i in range((x-margin)//step*step,x+SIZE+margin,step):
        for j in range((y-margin)//step*step,y+SIZE+margin,step):
            q = load(country,i,j)
            if q is None:
                continue
            dx,dy = i-x,j-y
            if dx or dy:
                ix = ((q[:,0]>=-margin-dx)&(q[:,0]<SIZE+margin-dx)&
                      (q[:,1]>=-margin-dy)&(q[:,1]<SIZE+margin-dy))
                q = q[ix]
            if len(q):
                b = q.astype(float)
                b[:,0] += dx
                b[:,1] += dy
                yield b


def belgium(x,y):
    for i in range((x-MARGIN)//100*100,x+SIZE+MARGIN,100):
        for j in range((y-MARGIN)//100*100,y+SIZE+MARGIN,100):
            file = RAW/'mns'/f'{i}_{j}.npz'
            if not file.is_file():
                continue
            z = np.load(file)
            p = z['xy']-[x,y]
            a = np.column_stack((p,z['z'],np.full(len(p),20),np.zeros(len(p))))
            yield a[(p.min(1)>=-MARGIN)&(p.max(1)<SIZE+MARGIN)]


def project(country,x,y):
    batches = list(square(country,x,y,MARGIN))
    if country=='be':
        batches.extend(belgium(x,y))
    if not batches:
        return
    b = np.vstack(batches)
    fit = ~split(b[:,:2]+[x,y])
    surface = (b[:,3]==2)&fit
    if not surface.any():
        return
    i,j = np.floor((b[:,:2]+MARGIN)/GRID).astype(int).T.clip(0,DIM-1)
    index = j*DIM+i
    def raster(select, value=None):
        out = np.bincount(index[select],weights=None if value is None else value[select],minlength=DIM*DIM)
        return out.reshape(DIM,DIM).astype('f')
    def filt(z,sigma):
        return cv2.GaussianBlur(z,(0,0),sigma)
    count = raster(surface)
    # Local linear interpolation of empty ground cells, with nearest land
    # only when no direct measurements exist within the neighbourhood.
    total = raster(surface,b[:,2])
    sigma = 1.3 if country=='be' else .85
    avg = filt(total,sigma)/filt(count,sigma).clip(1.e-9)
    distance,nearest = distance_transform_edt(count<.5,return_indices=True)
    nearby = tuple(nearest)
    mid = filt(total,2.2)/filt(count,2.2).clip(1.e-9)
    height = np.where(distance<=1.01,avg,np.where(distance<4,mid,avg[nearby]))
    power = (b[:,4]+9.75)/9 if country=='de' else (b[:,4]-110)/540
    power = filt(raster(surface,power.clip(-.5,1.32)),.85)/filt(count,.85).clip(.02)
    delta = b[:,2]-height[j,i]
    objects = (b[:,3]!=2)&fit
    # A short continuous band above the ground is a more useful guardrail
    # observation than the single highest return, often a leaf or a crane.
    low = raster(objects&(delta>.34)&(delta<1.65))
    high = raster(objects&(delta>2.8))
    if country=='be':
        low = np.clip(filt(low,1.15)*4,0,1)
        high = np.clip(filt(high,1.15)*4,0,1)
    else:
        low = 1.-np.exp(-low*.72)
        high = 1.-np.exp(-high*.62)
    tile = np.stack((height,low,high,power,distance*GRID),axis=2).astype('f')
    np.save(LOCATION/f'{x}_{y}.npy',tile)


def create(country,refresh=False):
    LOCATION.mkdir(exist_ok=True,parents=True)
    path = guide('spa') if country=='be' else corridor(country)
    keys = covering_tiles(path,SIZE,94)
    if country == 'de':
        a,b,c,d = ARENA
        keys = sorted(set(keys).union((i,j) for i in range(a//SIZE*SIZE,c,SIZE)
                                      for j in range(b//SIZE*SIZE,d,SIZE)))
    for idx,(x,y) in enumerate(keys):
        file = LOCATION/f'{x}_{y}.npy'
        if refresh or not file.exists():
            project(country,x,y)
        if idx%100==0:
            print(country,idx,len(keys),flush=True)


@lru_cache(maxsize=48)
def field(x,y):
    file = LOCATION/f'{x}_{y}.npy'
    return np.load(file,mmap_mode='r') if file.exists() else None


def sample(xy,channels=(Z,)):
    """Interpolate survey values in national coordinates, preserving precision."""
    p = xy.reshape(-1,2)
    out = np.zeros((len(p),len(channels)),np.float32)
    for k,c in enumerate(channels):
        if c==Z:
            out[:,k] = np.nan
        if c==GAP:
            out[:,k] = 100.
    key = np.floor(p/SIZE).astype(int)
    ids = key[:,0]*100000+key[:,1]
    order = ids.argsort(kind='stable')
    group = np.split(order,np.flatnonzero(np.diff(ids[order]))+1)
    for ix in group:
        if not len(ix):
            continue
        x,y = key[ix[0]]*SIZE
        data = field(x,y)
        if data is None:
            continue
        q = (p[ix]-[x,y])/GRID + (R-.5)
        i,j = np.floor(q).astype(int).T
        u,v = (q-[0,0]).T-[i,j]
        u,v = u[:,None],v[:,None]
        m = data[:,:,channels]
        out[ix] = ((1-u)*m[j,i]+u*m[j,i+1])*(1-v)+((1-u)*m[j+1,i]+u*m[j+1,i+1])*v
    return out.reshape((*xy.shape[:-1],len(channels)))


if __name__=='__main__':
    for key in sys.argv[1:]:
        create(key.strip('+'),refresh=key.endswith('+'))
