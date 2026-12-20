"""Surface observations in the horizontal plane, including junctions.

The image products are never used as textures. Classify paving, aggregate,
grass and solid coloured bands. Retain only a small field near the edges of
materials. A sample at a switchback has one value irrespective of which
branch a vehicle uses to reach it.
"""
import numpy as np
from pyproj.enums import TransformDirection
from mesh import load
from stations import local,transform
from stripes import PHOTOS
from orthophoto import sample as photo
from relief_map import sample as relief, RETURN,GAP,LOW,HIGH

TILE = 16
GRID = 32
HALO = 1
PITCH = TILE/GRID
GROUP = 7
PAD = 20
SIDE = GROUP*GRID+2*PAD
DIM = GRID+2*HALO
GRASS,GRAVEL,PAVED,WHITE,RED,YELLOW,GREEN,BLUE,NAVY,CYAN = range(10)
MATERIALS = ['grass','gravel','paved','white','red','yellow','green','blue','navy','cyan']


def world(site,q):
    return (local(site.name,q)-site.t['offset'])*[1,-1]


def grid(site):
    # The furthest point of any face is <= 2.84 m from one of its
    # corners. Include neighbours even if there are no vertices inside
    # that tile, e.g. a thin triangular slice at a page corner.
    m = load(site.name,'mesh')
    p = world(site,np.vstack((m['deck'][:,[0,7,13,20]].reshape(-1,2),m['extra'])))
    keys = []
    for a,b in [(-3.,-3.),(-3.,3.),(3.,-3.),(3.,3.)]:
        x,y = np.floor((p+[a,b])/TILE).astype(int).T
        keys.append(y*65536+x+32768)
    y,x = np.divmod(np.unique(np.concatenate(keys)),65536)
    return np.column_stack((x-32768,y)).astype(np.int32)


def native(site,p):
    x,y = transform(site.name).transform(p[...,0]+site.t['offset'][0],
            site.t['offset'][1]-p[...,1],direction=TransformDirection.INVERSE)
    return np.stack((x,y),axis=-1)


def coordinates(site,key):
    origin = key*TILE*GROUP+(0.5-PAD)*PITCH
    d = (SIDE-1)*PITCH
    # A local change of basis over this small patch. Check against the
    # exact transformation before using it for the whole image.
    a,b,c,z = native(site,origin+[[0,0],[d,0],[0,d],[d,d]])
    if np.linalg.norm(z+a-b-c)>.001:
        raise ValueError('projection residual over one millimetre')
    t = np.linspace(0,1,SIDE)[:,None]
    return a+(t*(b-a))[None]+(t*(c-a))[:,None]


def group_keys(tiles):
    b = tiles//GROUP
    keys = b[:,1]*65536+b[:,0]+32768
    for key in np.unique(keys):
        ix = np.flatnonzero(keys==key)
        yield b[ix[0]],ix


def image(site,p):
    # Reproject the original tiles after each fit. A page number alone
    # does not identify the world samples if the timing datum moves.
    src = PHOTOS[site.name]
    rgb = photo(src,p,missing=True)
    extra = {'spa':'spw24','sarthe':'ignir'}.get(site.name)
    fields = relief(p,(RETURN,GAP,LOW,HIGH))
    aux = np.rint((fields*[160,64,255,255]+[52,0,0,0]).clip(0,255)).astype('u1')
    layers = [rgb,aux]
    if extra:
        layers.append(photo(extra,p,missing=True))
    return np.concatenate(layers,axis=2)
