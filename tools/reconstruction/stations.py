"""Reference line, timing plane and equal-distance stations for the game.

Only here is the alignment placed in the local, true-north map of the game's
distant landscape. All survey work is kept in the native metric CRS.
"""
from functools import lru_cache
import sys
import numpy as np
import pyproj
from alignment import SURVEY, periodic, Curve, speed
from route import length, unit
from sources import EPSG
from landmarks import CONTROL
from ribbon import lap, signed_steps
from straights import ease

# Geographic references of the retained bare-earth/forest terrain, ETRS89.
REGIONS = {
    3812:(50.44309992575,5.96601696364,350),
    2154:(47.94987446,.20753731,40),
    25832:(50.33400854,6.94529323,280),
}


@lru_cache(None)
def transform(name):
    lat,lon,_ = REGIONS[EPSG[name]]
    c = pyproj.CRS(f'+proj=tmerc +lat_0={lat} +lon_0={lon} +ellps=GRS80 +units=m')
    return pyproj.Transformer.from_crs(EPSG[name],c,always_xy=True)


def local(name, p):
    x,y = transform(name).transform(p[...,0],p[...,1])
    return np.stack((x,y),axis=-1)


def common_section(a,b,s):
    ns = np.load(SURVEY/'nordschleife-pair.npz')
    domain = (s>4385)&(s<24960)
    k = np.nonzero(domain)[0]
    c = Curve(ns['ref'])
    u,match = c.nearest((a[k]+b[k])*.5)
    if np.max(speed((a[k]+b[k])*.5-match))>.85 or np.min(np.diff(u))<=0:
        raise ValueError('Misregistration in shared Nordschleife')
    mix = ease((s[k]-4385)/55)*ease((24960-s[k])/55)
    for edge,tag in zip([a,b],'LR'):
        copy = periodic(c.s[:-1],ns[tag],c.total)
        edge[k] += (copy(u)-edge[k])*mix[:,None]


def stations(name):
    pair = np.load(SURVEY/f'{name}-pair.npz')
    a,b = pair['L'],pair['R']
    if name=='nurburgring24h':
        common_section(a,b,pair['s'])
    ref,norm,shift = lap(a,b)
    grid = local(name,ref)
    m = np.r_[0,np.cumsum(length(grid))]
    total = float(m[-1])
    count = round(total)
    segment = periodic(m[:-1],ref,total)
    # Refine the point on the transverse painted line in the source plane.
    control = np.array(CONTROL[name])
    zero = m[np.argmin(speed(ref-control))]
    for _ in range(6):
        zero -= (segment(zero)-control)@segment(zero,1)
    u = (np.arange(count)*total/count+zero)%total
    def bake(q):
        return periodic(m[:-1],q,total)(u)
    path = segment(u)
    L,R = bake(a),bake(b)
    N = unit(L-R)
    grid = local(name,path)
    origin = grid[0]
    xy = grid-origin
    mapL,mapR = local(name,L)-origin,local(name,R)-origin
    normal = unit(mapL-mapR)
    edges = np.column_stack((speed(mapL-xy),speed(mapR-xy)))
    step = total/count
    turn = np.arctan2(normal[:,0]*np.roll(normal[:,1],-1)-normal[:,1]*np.roll(normal[:,0],-1),
                      (normal*np.roll(normal,-1,axis=0)).sum(1))
    k = (turn+np.roll(turn,1))/(2*step)
    if abs(turn.sum()+2*np.pi)>.001 or min(signed_steps(L,N).min(),signed_steps(R,N).min())<=0:
        raise ValueError(f'{name}: invalid direction or reversed station')
    if np.max(abs(speed(xy[1:]-xy[:-1])-step))>.012:
        raise ValueError(f'{name}: non-uniform station spacing')
    print(name, count, 'stations',round(total,3),'m, datum',path[0].round(2),
          'terrain offset',origin.round(3),'k', abs(k).max().round(4),'width m',
          np.percentile(edges.sum(1),[0,50,100]).round(2))
    np.savez(SURVEY/f'{name}-stations.npz',path=path,N=N,L=L,R=R,xy=xy,normal=normal,k=k,edges=edges,
             length=total,offset=origin,datum=REGIONS[EPSG[name]][2])


if __name__=='__main__':
    for name in sys.argv[1:]:
        stations(name)
