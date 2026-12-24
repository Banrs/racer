"""Guardrail, pit-wall and tyre-face observations from the surveyed height field.

Locate the leading face of the first continuous low, vertical feature outside
the paint. A new run can start at any offset. A break is never a diagonal wall.
"""
import sys
import numpy as np
from scipy.ndimage import gaussian_filter
from sources import SURVEY


def candidate_track(reward,step,cut_cost=2.1):
    n,width = reward.shape
    # Local continuation, or the start of a disconnected wall at a gate.
    dx = np.arange(-7,8)
    target = np.arange(width)
    index = target[:,None]+dx
    jump = abs(dx*step)
    penalty = (.105*jump+.25*jump**2+
               np.where((index < 0)|(index>=width),1e5,0)).astype('f')
    np.clip(index,0,width-1,out=index)
    prev = np.zeros(width,'f')
    history = np.empty((n+75,width),'i2')
    for j in range(-75,n+75):
        distance = prev[index]+penalty
        i = np.argmin(distance,axis=1)
        cost = distance[target,i]
        k = int(prev.argmin())
        exit_cost = prev[k]+cut_cost
        if j>=0:
            history[j] = np.where(cost<exit_cost,index[target,i],k)
        prev = (np.minimum(cost,exit_cost)-reward[j%n])
        prev -= prev.min()
    last = int(np.argmin(prev))
    line = np.empty(n,'i4')
    for j in range(n+74,-1,-1):
        if j<n:
            line[j] = last
        last = history[j,last]
    return line


def observe(name,side):
    data = np.load(SURVEY/f'{name}-{side}-verge.npz')
    d = data['d']
    step = data['step'].item()
    a = data['low']
    signal = gaussian_filter(a,(1.03,.9),mode=('wrap','nearest'))
    signal[:,d<.14] = 0
    # Saturate strong signals, so a dense tyre stack or tree behind a rail
    # does not attract the fitted line. Penalise crossings of an earlier rail.
    score = np.tanh(signal*4.6)
    first = np.maximum.accumulate(score,axis=1)
    reward = score-.003*d
    reward[:,4:] -= .86*first[:,:-4]
    reward[:,d<.14] = -5.
    prior = np.maximum.accumulate(signal,axis=1)
    reward[:,2:] += .2*(signal[:,2:]-prior[:,:-2]).clip(-.2,.15)
    peak = candidate_track(reward.astype('f'),step)
    i = np.arange(len(peak))
    strength = signal[i,peak]
    # Subcell inward-facing half-height position. In a stack of tyres the
    # distance to the front face differs appreciably from the brightest cell.
    k = peak.copy()
    threshold = np.clip(.43*strength,.07,.30)
    for _ in range(10):
        k -= (signal[i,k-1]>threshold)&(k>1)
    blend = ((signal[i,k]-threshold)/(signal[i,k]-signal[i,k-1]).clip(.001)).clip(0,1)
    clearance = d[k]-blend*step+.12
    good = strength>.105
    return clearance,strength,good


def runs(signal,gap=0):
    ids = np.nonzero(signal)[0]
    return [(int(a[0]),int(a[-1])) for a in np.split(ids,np.flatnonzero(np.diff(ids)>gap+1)+1) if len(a)>0]


def measure(name):
    stats = {}
    for side in 'LR':
        d,quality,ok = observe(name,side)
        holes = runs(~ok,2)
        steps = runs((np.abs(d-np.roll(d,1))>1.8),3)
        print(name,side,'coverage',round(ok.mean(),3),'breaks',len(steps),'clearance',
              np.percentile(d[ok],[0,1,10,50,90,99,100]).round(2), flush=True)
        print('missing',[(a,b)for a,b in holes if b-a>6][:38])
        stats[side] = d
        stats['q'+side] = quality
    np.savez(SURVEY/f'{name}-barriers.npz',**stats)


if __name__=='__main__':
    for arg in sys.argv[1:]:
        measure(arg)
