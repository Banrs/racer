"""Infer surface types from the survey rasters and independently built roads.

The classifications differ between surveys. Do not confuse a shadow with a
change in surfacing, a bleached patch of paint with a change in material, or
a dry lawn with a gravel bed. No text or logos from the photos are sampled
by the game.
"""
import sys
import numpy as np
import cv2
import shapely as sh
from scipy.spatial import cKDTree
from ground_cover import (image, coordinates, world, grid, group_keys, PITCH,
                          GRID, PAD, SIDE, GROUP, DIM, HALO, GRASS, PAVED, GREEN, MATERIALS)
from mesh import Course
from bands import shapes
from runoff import runoffs
from loose_edges import windows, encode_edges
from sources import SURVEY

def between(s,*limits):
    mask = np.zeros_like(s,bool)
    for a,b in limits:
        mask |= (s>=a)&(s<=b)
    return mask


def soft(mask,r):
    return cv2.GaussianBlur(mask.astype('f'),(0,0),r/PITCH)


def islands(a,minimum=3.):
    n,l,stats,_ = cv2.connectedComponentsWithStats(a.astype('u1'),connectivity=8)
    keep = stats[:,cv2.CC_STAT_AREA]*PITCH**2 >= minimum
    keep[0] = False
    return keep[l]


def cleaned(mask,minimum,sigma=.65,bias=.47):
    q = soft(mask,sigma)
    return islands(q>bias,minimum)


def spa(a,s,lat):
    r,g,b,_,gap,low,high,oldr,oldg,oldb = a
    # SPW 2026 is brighter than the 2024 summer flight. Use both to
    # distinguish the mint safety bands and the deeper green of the sod.
    g1 = (g-r>7)&(g-b>2)&(r<176)
    g2 = (oldg-oldr>9)&(oldg-oldb>3)&(oldg<157)
    plant = (g1|g2|((g-r>1)&(b<98)&(g<80)))&((g<151)|(oldg<131))
    grass = (soft(plant,.52)>.39)|((soft(high>.63,1.)>.27)&(g<138)&(r<120))
    # Ignore wall markings and sponsor lettering. The broad red and
    # yellow sweeps are independent features drawn over this field.
    paint = np.zeros(s.shape,'u1')
    mint = (g-r>26)&(b-r>17)&(g-b<48)&(g>136)
    paint[cleaned(mint,7,.58)] = GREEN
    return grass,paint


def france(a,s,lat):
    r,g,b,power,gap,low,high,ir,_,_ = a
    # IGN's false-colour flight gives a direct vegetation test. Where
    # a canopy hides the verge use the intensity of ground returns.
    grass = ((ir-r>8)&(power>.25))|((power>.51)&(g<151)&(g-b>1))|((ir-r>31)&(gap>.41))
    paint = np.zeros(s.shape,'u1')
    return grass,paint


def germany(a,s,lat,combined):
    r,g,b,power,gap,low,high = a
    forest = (s>4385)&(s<24915) if combined else np.ones(s.shape,bool)
    # Dry grass throughout the GP complex has a strong return and
    # yellow hue. Fresh asphalt in the forest reflects very little.
    grass = ((power>.45)&(g<167)&(abs(g-b)<56)) | ((power>.28)&(g-b>4)&(r<175))
    grass |= (gap>.8)&((high>.12)|((g-r>0)&(g-b>3))) | ((power>.33)&(high>.44)&(g<110))
    grass |= (forest&(g<82)&(b-g<18)&(power>.18))
    paint = np.zeros(s.shape,'u1')
    paint[cleaned(~forest&(g-r>20)&(b-r>11)&(g>113),5.5,.52)] = GREEN
    return grass,paint


def in_shape(geom,p):
    a,b,c,d = geom.bounds
    if p[:,:,0].max()<a or p[:,:,1].max()<b or p[:,:,0].min()>c or p[:,:,1].min()>d:
        return np.zeros(p.shape[:2],bool)
    return sh.contains_xy(geom,p[:,:,0],p[:,:,1])


# 4-bit signed distances, represented by a label and a magnitude.
# The centre of bin 1 is 21 mm from the edge. Bin 15 saturates.
BIN = .042


def overlay(tag,gap,tone,shape):
    """Place a fitted strip directly in the field. Only cells within
    one filter footprint need exact point-to-segment distances. Painting
    a supersampled bitmap first would still introduce 12.5 cm stairs
    at shallow angles, particularly noticeable at a driver’s eye height.
    """
    size = tag.shape[0]
    shape = sh.clip_by_rect(shape,-3,-3,size+3,size+3)
    if shape.is_empty:
        return
    a,b,c,d = shape.bounds
    x0,y0 = max(0,int(a)-2),max(0,int(b)-2)
    x1,y1 = min(size,int(c)+3),min(size,int(d)+3)
    if x0>=x1 or y0>=y1:
        return
    region = tag[y0:y1,x0:x1]
    weight = gap[y0:y1,x0:x1]
    x,y = np.arange(x0,x1)+.5,np.arange(y0,y1)+.5
    sh.prepare(shape)
    inside = sh.contains_xy(shape,x[None,:],y[:,None])
    if not np.any(inside):
        return
    near = cv2.morphologyEx(inside.astype('u1'),cv2.MORPH_GRADIENT,np.ones((5,5),'u1'))
    v,u = np.where(near)
    if len(u):
        dist = sh.distance(sh.points(x[u],y[v]),shape.boundary)*PITCH
        steps = np.minimum(15,1+np.floor(dist/BIN)).astype('u1')
    weight[inside] = 15
    if len(u):
        # An intervening layer may fully occlude an earlier edge.
        # Only reduce confidence on the opposite side of this one.
        diff = region[v,u]!=tone
        weight[v,u] = np.where(inside[v,u],steps,np.where(diff,np.minimum(steps,weight[v,u]),weight[v,u]))
    region[inside] = tone


class Materials:
    def __init__(self,site):
        self.site = site
        t = site.t
        self.tree = cKDTree(t['path'])
        self.soft_edges = windows(site)
        self.road = site.limits
        # The flush red/white link-road kerbs are analytic paint in
        # the renderer. Reserve their concrete footprint in the contact
        # field too, including a narrow bedding strip around the blocks.
        blocks = [sh.LineString(path).buffer(.5*width+.16)
                  for path,width,tone in site.join.stripes if tone==8]
        self.add = sh.union_all(site.pits+site.join.pavement+site.join.limits+blocks)
        # Gravel is exclusively survey-controlled. Dry grass, shadows on
        # gravel and even tarpaulins can all fool a colour classifier.
        self.bands = [(tone,world(site,path)/PITCH) for tone,path in runoffs(site)]
        self.paints = []
        for tone,path in shapes(site.name):
            if not sh.Polygon(path).is_valid:
                raise ValueError('crossed painted band')
            if tone < PAVED:
                raise ValueError('Loose surface in a paint layer')
            self.paints.append((tone,world(site,path)/PITCH))
        # Keep the surveyed pit roads intact over every band. The
        # raised deck covers the main road, so move the protected edge
        # one metre under it. Using a hard raster mask for this step
        # alone makes little staircases where a pit and bed meet.
        protected = self.road.buffer(-1.).union(self.add)
        self.keep = sh.transform(protected,lambda p:world(site,p)/PITCH)
        sh.prepare(self.road)
        sh.prepare(self.add)

    def vicinity(self,p):
        # Local route reference used only to limit the type of observation,
        # never to stretch a shape across the gravel or through a split.
        dist,k = self.tree.query(p[::6,::6])
        i = k.repeat(6,axis=0).repeat(6,axis=1)[:SIDE,:SIDE]
        t = self.site.t
        d = p-t['path'][i]
        return i,(d*t['N'][i]).sum(2)

    def classify(self,key):
        site = self.site
        p = coordinates(site,key)
        data = image(site,p)
        a = data.astype('f').transpose(2,0,1)
        a[3] = (a[3]-52)/160.
        a[4] /= 64.
        a[5:7] /= 255.
        s,d = self.vicinity(p)
        if site.name=='spa':
            grass,paint = spa(a,s,d)
        elif site.name=='sarthe':
            grass,paint = france(a,s,d)
        else:
            grass,paint = germany(a,s,d,site.name=='nurburgring24h')
        grass = cleaned(grass,6,.63,.45)
        field = np.where(grass,GRASS,PAVED).astype('u1')
        # Replace the noisy colour response at large sweeps with the
        # measured curves. Keep the green apron around the coloured bands.
        if site.name=='sarthe':
            # Yellow anti-cut ribs are drawn individually on the asphalt.
            field[between(s,(13362,13398))&(d<0)&(d>-9.55)] = PAVED
        field[paint!=0] = paint[paint!=0]
        # The observation can be obscured by cars, under trees and under
        # bridges. The independently fitted roads are guaranteed asphalt.
        road = in_shape(self.road,p)
        paths = in_shape(self.add,p)
        field[road|paths] = PAVED
        # A separate mesh owns the racing surface up to the centre
        # of the paint, and the full raised kerb. Let adjacent materials
        # run under it. The pit and link roads are part of this field
        # and need protection to their actual edges.
        return field

    def encode(self,key,field):
        first,second = np.zeros((2,SIDE,SIDE),'f')
        tag = np.zeros(first.shape,'u1')
        for q in np.unique(field):
            f = soft(field==q,.52 if q<=PAVED else .36)
            win = f>first
            second = np.where(win,first,np.maximum(second,f))
            first = np.maximum(first,f)
            tag[win] = q
        gap = (1+np.floor(14*np.minimum((first-second)*1.48,1.))).astype('u1')
        origin = key*GROUP*GRID-PAD
        def apply_layer(items):
            for tone,xy in items:
                uv = xy-origin
                if np.any(uv.max(0)<-2) or np.any(uv.min(0)>SIDE+2):
                    continue
                overlay(tag,gap,tone,sh.Polygon(uv))
        apply_layer(self.bands)
        x,z = origin
        q = sh.clip_by_rect(self.keep,x-4,z-4,x+SIDE+4,z+SIDE+4)
        if not q.is_empty:
            overlay(tag,gap,PAVED,sh.transform(q,lambda p:p-origin))
        # A wide pit apron remains paved even under the coloured
        # portions. End the paint on its own line at a splitter.
        apply_layer(self.paints)
        packed = tag+(gap<<4)
        return encode_edges(packed,tag,self.soft_edges,origin)


def generate(site):
    m = Materials(site)
    tiles = grid(site)
    data = np.zeros((len(tiles),DIM,DIM),'u1')
    for key,ix in group_keys(tiles):
        field = m.encode(key,m.classify(key))
        start = (tiles[ix]%GROUP)*GRID+PAD-HALO
        for i,(x,z) in zip(ix,start):
            data[i] = field[z:z+DIM,x:x+DIM]
    # Copy the owning cell after all morphology. A connected component
    # intersecting an image margin can otherwise disagree in the border.
    # Horizontal first, then vertical, including the four corner samples.
    lookup = {tuple(q):k for k,q in enumerate(tiles)}
    for x,z in [(1,0),(0,1)]:
        view = data if x else data.transpose(0,2,1)
        for i,(a,b) in enumerate(tiles):
            j = lookup.get((a+x,b+z))
            if j is not None:
                view[i,:,-1] = view[j,:,1]
                view[j,:,0] = view[i,:,-2]
    print(site.name,'areas in m² (including margins)',dict(zip(MATERIALS+['grass/gravel'],
        np.round(np.bincount((data[:,1:-1,1:-1]&15).ravel(),minlength=len(MATERIALS))*PITCH**2).astype(int).tolist())),flush=True)
    np.savez(SURVEY/f'{site.name}-cover.npz',tiles=tiles,field=data)


if __name__=='__main__':
    for name in sys.argv[1:]:
        generate(Course(name))
