"""Open curves for independently surveyed pit routes."""
import sys
import numpy as np
from scipy.interpolate import CubicSpline,PchipInterpolator
from pit_controls import BRANCHES
from route import unit
from sources import SURVEY
from alignment import speed


def path_of(obs):
    # The surveyed garage fronts are tangents. Without bearing controls
    # at both ends a natural spline through a 215 m gap can displace the
    # fast lane by a third of a metre. Keep curvature off these spans.
    controls = []
    for u,v in zip(obs,obs[1:]):
        controls.append(u)
        distance = np.linalg.norm(np.subtract(v[:2],u[:2]))
        if distance>75:
            controls.extend(np.linspace(u,v,round(distance/11)+1)[1:-1])
    data = np.asarray([*controls,obs[-1]])
    xy = data[:,:2]
    chord = np.r_[0,np.cumsum(speed(np.diff(xy,axis=0)))]
    for _ in range(3):
        curve = CubicSpline(chord, xy, bc_type='natural')
        t = np.unique(np.r_[chord,np.arange(0,chord[-1],.2)])
        arc = np.r_[0,np.cumsum(speed(np.diff(curve(t),axis=0)))]
        chord = np.interp(chord,t,arc)
    s = np.linspace(0,arc[-1],1+round(arc[-1]))
    u = np.interp(s,arc,t)
    p = curve(u)
    tdir = unit(curve(u,1))
    N = np.column_stack((-tdir[:,1],tdir[:,0]))
    w = PchipInterpolator(chord,data[:,2:4],axis=0)(s)
    L,R = p+N*w[:,0,None],p-N*w[:,1,None]
    return dict(path=p,N=N,L=L,R=R,edges=w,s=s,control=chord)


def branches(name):
    return {key:path_of(obs) for key,obs in BRANCHES[name].items()}


def validate(name):
    import shapely as sh
    from scipy.spatial import cKDTree
    route = np.load(SURVEY/f'{name}-stations.npz')
    tree = cKDTree(route['path'])
    for key,pit in branches(name).items():
        p,N = pit['path'],pit['N']
        k = speed(np.diff(N,axis=0))
        joins = tree.query(p[[0,-1]])[1]
        print(name,key,'length',round(pit['s'][-1],1),'joins',joins,
              'max curvature',round(k.max(),3),'at',k.argmax(),
              'simple',sh.Polygon(np.vstack((pit['L'],pit['R'][::-1]))).is_valid,
              'width',np.percentile(pit['edges'].sum(1),[0,50,100]).round(2))
        assert min((np.diff(pit[side],axis=0)*np.column_stack((N[:-1,1],-N[:-1,0]))).sum(1).min() for side in 'LR')>0


if __name__=='__main__':
    for name in sys.argv[1:]:
        validate(name)
