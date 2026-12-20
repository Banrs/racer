"""Local shoulders where the stones grade into sod.

Aerial controls are windows on the surveyed outline, *not* extra gravel
beds. Only adjoining grass and gravel can participate. The spread is
estimated from the soft margins on the photos; it is not a measurement
of friction. Deliberately omit the sharply cut junction at Fagnes.
"""
import cv2
import numpy as np
from ground_cover import GRASS, GRAVEL, PITCH, world
from mesh import load
from runoff import Plan

# The low nibble identifies mixed cover. Its high nibble is the actual
# gravel fraction rather than a boundary confidence (ground.js).
MIXED = 10


def windows(site):
    plan = Plan(site)
    def area(side,spread,a,b,low,high,track=None):
        plan.strip(side,spread,f'{a},{low},{high} {b},{low},{high}',track)
    if site.name in ('nordschleife','nurburgring24h'):
        # DOP20: Aremberg entrance/exit, two ends of Brünnchen II,
        # the narrow interrupted grass fillet in front of Pflanzgarten.
        t = load('nordschleife','stations')
        for a,b,lo,hi,spread in [(3856,3887,0,14,.78),(3997,4031,0,13,.49),
                                  (14493,14520,.9,10,.48),(14580,14611,1,11,.50),
                                  (15359,15487,.2,3.9,.40),(15467,15488,.5,13,.66)]:
            area('L',spread,a,b,lo,hi,t)
    if site.name=='nurburgring24h':
        # Ford exit, Dunlop grass tongues, Schumacher-S and the uphill
        # taper beyond the right hander. Exclude the service road.
        area('R',.68,1300,1412,1,19)
        area('L',.61,1489,1521,.9,19)
        area('L',.74,1815,1888,1,16)
        draw = plan.patch(352949.859,5576722.868,-.16582,.986156)
        draw(.75,'-94,-2 | -60,46 | -16,53 | 2,27 | -60,2')
        area('L',.63,2132,2187,.2,19)
        area('L',.56,2252,2397,1,13)
        area('R',.48,2468,2510,.8,6)
        area('L',.64,3080,3107,.5,17)
        area('L',.64,3260,3304,1,21)
        area('L',.57,3560,3789,.3,10)
    elif site.name=='sarthe':
        # IGN 2025: the inside spur of the Esses and the irregular
        # tip of the last bed on the approach to the Ford chicanes.
        area('R',.47,1090,1128,.8,8)
        area('R',.54,1213,1251,1,12)
        area('L',.53,13348,13369,3,16)
    elif site.name=='spa':
        # Narrow bare strip at the far end of the Blanchimont run-off.
        area('R',.71,6461,6469,7.6,18.2)
    return [(spread,world(site,p)/PITCH) for spread,p in plan.items]


def encode_edges(packed,tag,regions,origin):
    for sigma,p in regions:
        q = p-origin
        height,width = tag.shape
        x,y = np.maximum(np.floor(q.min(0)).astype(int)-6,0)
        u,v = np.minimum(np.ceil(q.max(0)).astype(int)+7,[width,height])
        if u<=x or v<=y:
            continue
        inside = np.zeros((v-y,u-x),'u1')
        cv2.fillPoly(inside,[np.rint((q-[x+.5,y+.5])*16).astype('i4')],1,shift=4)
        surface = tag[y:v,x:u]
        # Do not blur across the edge of a road, kerb, paint or pit.
        plain = (surface==GRASS)|(surface==GRAVEL)
        def amount(label):
            return cv2.GaussianBlur((surface==label).astype('f'),(0,0),sigma/PITCH)
        grass,stone = amount(GRASS),amount(GRAVEL)
        fraction = np.rint(15*stone/np.maximum(stone+grass,.0001)).astype('u1')
        take = (inside>0)&plain&(stone+grass>.82)&(fraction>0)&(fraction<15)
        packed[y:v,x:u][take] = MIXED+(fraction[take]<<4)
    return packed
