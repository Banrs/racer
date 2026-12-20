"""Continuous grade and crossfall along each open pit lane.

Use separate observations even where a lane runs parallel to the race strip.
Bridge decks are selected from the through alignment, independently of the
classification the operator gave a point.
"""
import sys
import numpy as np
from scipy.ndimage import median_filter, gaussian_filter1d
from sources import SURVEY
from pitlanes import branches
from points import vicinity, split
from pavement import median_by_index, block
from route import unit


def open_project(leg,xy,hint):
    p,N = leg['path'],leg['N']
    T = np.column_stack((N[:,1],-N[:,0]))
    i = np.clip(hint,0,len(p)-2)
    for _ in range(6):
        j = i+1
        a,b = ((xy-p[i])*T[i]).sum(1),((xy-p[j])*T[j]).sum(1)
        u = a/(a-b).clip(.10)
        k = np.clip(i+np.floor(u.clip(-4,4)).astype(int),0,len(p)-2)
        if np.array_equal(k,i):
            break
        i = k
    i = j-1
    v = np.clip(u,0,1)[:,None]
    normal = unit(N[i]+(N[j]-N[i])*v)
    d = np.sum((xy-p[i]-(p[j]-p[i])*v)*normal,axis=1)
    w = leg['edges']
    widths = w[i]+(w[j]-w[i])*v
    return i+u,d,(d+widths[:,1])/widths.sum(1)


def surface(H,s,t):
    x = t*(H.shape[1]-1)
    i = np.clip(s.astype(int),0,len(H)-2)
    j = np.clip(x.astype(int),0,H.shape[1]-2)
    a = H[i,j]+(H[i+1,j]-H[i,j])*(s-i)
    b = H[i,j+1]+(H[i+1,j+1]-H[i,j+1])*(s-i)
    return a+(b-a)*(x-j)


def seed_for(leg,rows):
    p = leg['path']
    n = len(p)
    s,d,t,z,kind,hold = rows.T
    use = (abs(d)<1.8)&(kind==2)&(hold==0)
    h,count = median_by_index(np.rint(s[use]).astype(int),z[use],n)
    i = np.arange(n)
    ok = count>0
    # Filter in profile, not in space. A fast lane can overfly another
    # road. Keep a continuous grade through holes or abrupt drops.
    for _ in range(5):
        q = np.interp(i,i[ok],h[ok])
        base = gaussian_filter1d(median_filter(q,13,mode='nearest'),6.,mode='nearest')
        ok &= abs(h-base)<.47
    return np.interp(i,i[ok],h[ok]),ok


def fit(name, tag, leg):
    p = leg['path']
    n = len(p)
    chunks = []
    for points,hint in vicinity(name,p,leg['edges'].max()+.2,subset='all'):
        xy = points[:,:2]
        s,d,t = open_project(leg,xy,hint)
        ok = (s>=0)&(s<n-1)&(t>=0)&(t<1)
        chunks.append(np.column_stack((s[ok],d[ok],t[ok],points[ok,2:4],split(xy[ok]))))
    hits = np.vstack(chunks)
    seed,mask = seed_for(leg,hits)
    s,d,t,z,kind,hold = hits.T
    close = np.abs(z-np.interp(s,np.arange(n),seed))<.35+.07*abs(d)
    # Do not fit the walls, garage doors and pit signs at the lateral limit.
    fit = (hold==0)&close&(t>.048)&(t<.952)
    check = (hold==1)&close&(t>.05)&(t<.95)
    m = 7
    width = leg['edges'].sum(1)
    settings = np.column_stack((np.full(n,3.7),1.67*(m-1)/width))
    H = block(np.column_stack((s[fit],t[fit],z[fit])),seed,m,settings)
    through = surface(H,np.arange(n),leg['edges'][:,1]/width)
    err = surface(H,s[check],t[check])-z[check]
    cross = np.diff(H,axis=1)*(m-1)/width[:,None]
    grade = np.diff(through)
    print(name,tag,'laser',fit.sum(),'reserved',check.sum(),'held-out cm',
          np.percentile(np.abs(err)*100,[50,95,99,100]).round(2),
          'max grade',round(abs(grade).max(),3),'at',abs(grade).argmax(),
          'max bank',round(abs(cross).max(),3),'at',abs(cross).max(1).argmax(),
          'max grade change',round(abs(np.diff(grade)).max(),4),flush=True)
    if not np.all(np.isfinite(H)):
        raise ValueError('non-finite pit lane heights')
    np.savez(SURVEY/f'{name}-{tag}-pit.npz',**leg,H=H,through=through,
             missing=~mask,check=hits[check,:4],residual=err)


def measured(name):
    return {tag:dict(np.load(SURVEY/f'{name}-{tag}-pit.npz')) for tag in branches(name)}


if __name__=='__main__':
    for name in sys.argv[1:]:
        for tag,leg in branches(name).items():
            fit(name,tag,leg)
