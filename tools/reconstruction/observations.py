"""Inverse of the paired-section coordinate system for laser observations.

Use the section planes rather than the closest discrete station. Fit and
independent check samples are interleaved spatially, never averaged together.
"""
import sys
import numpy as np
from sources import SURVEY
from points import vicinity, split


def along(track, xy, hint):
    path,N = track['path'],track['N']
    T = np.column_stack((N[:,1],-N[:,0]))
    size = len(path)
    i = hint
    for _ in range(5):
        j = (i+1)%size
        a = ((xy-path[i])*T[i]).sum(1)
        b = ((xy-path[j])*T[j]).sum(1)
        u = a/np.maximum(a-b,.18)
        out = ((u<0)|(u>1))
        if not out.any():
            break
        i = (i+np.floor(u.clip(-5,5)).astype(int))%size
    i = (j-1)%size
    u = np.clip(u,0.,1.)
    normal = N[i]+(N[j]-N[i])*u[:,None]
    delta = xy-path[i]-(path[j]-path[i])*u[:,None]
    d = np.sum(delta*normal,axis=1)
    f = i+u
    return f%size,d


def scan(name,reach=18):
    with np.load(SURVEY/f'{name}-stations.npz') as z:
        track = {k:z[k] for k in ['path','N']}
    chunks = []
    for points,i in vicinity(name,track['path'],reach,subset='all'):
        xy = points[:,:2]
        station,d = along(track,xy,i)
        hits = np.empty((len(points),6),'f')
        hits[:,0],hits[:,1] = station,d
        hits[:,2:5] = points[:,2:5]
        hits[:,5] = split(xy)
        chunks.append(hits)
    a = np.vstack(chunks)
    order = np.argsort(a[:,0],kind='stable')
    file = SURVEY/f'{name}-hits.npy'
    buf = np.lib.format.open_memmap(file,'w+',dtype='f',shape=a.shape)
    for k in range(0,len(a),500000):
        part = slice(k,k+500000)
        buf[part] = a[order[part]]
    print(name,len(a),'survey points',round(a[:,5].sum()),'reserved',flush=True)


if __name__=='__main__':
    for name in sys.argv[1:]:
        scan(name)
