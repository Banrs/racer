"""Review sections in the fitted frame. These are search transects only.
For the mesh, branches and runoffs are built in the plane.
"""
import sys
import numpy as np
from sources import SURVEY
from relief_map import sample, Z, LOW, HIGH, RETURN, GAP
from orthophoto import sample as photo
from stripes import PHOTOS

STEP = .25
OFFSETS = np.arange(-2.,84.,STEP)


def strip(name, side):
    data = np.load(SURVEY/f'{name}-stations.npz')
    edge = data[side]
    normal = data['N']*(1 if side=='L' else -1)
    n = len(edge)
    sig = np.empty((n,len(OFFSETS),5),'f')
    rgb = np.empty((n,len(OFFSETS),3),'u1')
    for k in range(0,n,640):
        i = slice(k,k+640)
        p = edge[i,None,:]+normal[i,None,:]*OFFSETS[None,:,None]
        sig[i] = sample(p,(Z,LOW,HIGH,RETURN,GAP))
        rgb[i] = photo(PHOTOS[name],p,missing=True)
    np.savez(SURVEY/f'{name}-{side}-verge.npz',step=STEP,d=OFFSETS,z=sig[:,:,0],low=sig[:,:,1],
             high=sig[:,:,2],power=sig[:,:,3],gap=sig[:,:,4],rgb=rgb)
    print(name,side,'no ground in first 8m',np.mean(np.isnan(sig[:,8:40,0])),
          'no nearby low returns',np.mean(sig[:,8:110,1].max(1)<.25),flush=True)


if __name__=='__main__':
    for name in sys.argv[1:]:
        for side in 'LR':
            strip(name,side)
