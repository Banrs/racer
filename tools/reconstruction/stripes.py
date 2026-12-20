"""Trace each painted edge on its own. Distances here are search coordinates only.

The first pass uses the public ways as a search window. Every following fit is in the
edge's own arc length and looks along its own normals, including around hairpins.
"""
import argparse
import numpy as np
from scipy.ndimage import gaussian_filter1d
from route import guide, left
from orthophoto import strip
from sources import SURVEY
from landmarks import WINDOWS

PHOTOS = {'spa': 'spw26', 'sarthe': 'ign25', 'nordschleife': 'dop', 'nurburgring24h': 'dop'}


def blur(x, sigma):
    return gaussian_filter1d(x, sigma, axis=0, mode='wrap')


def ridge(rgb, step):
    """Emphasise a thin pale stripe over the locally measured pavement.

    Columns point outwards. The approach to a white kerb is a step in luminance,
    whereas the unbroken stripe along a straight is a ridge.
    """
    rgb = rgb.astype('f')
    lum = rgb.min(axis=2)*.76 + rgb.mean(axis=2)*.24
    def ahead(delta):
        return np.take(lum, np.arange(lum.shape[1])+round(delta/step), axis=1, mode='clip')
    inner = .5*(ahead(-.5) + ahead(-.8))
    outer = .5*(ahead(.45) + ahead(.7))
    clear = ((lum-inner) / (inner*.42+12)).clip(-.2,1.5)
    contrast = ((lum-outer) / (inner*.45+15)).clip(-.5,1.2)
    step_in = ((ahead(.15)-ahead(-.18)) / (inner*.38+20)).clip(-.6,1.)
    pale = ((lum-100)/130).clip(0,1)
    return blur(.47*clear + .28*contrast + .18*step_in + .13*pale, .85)


def walk(score, cost, jump):
    """Circular minimum-cost line. Back pointers allow a few unpainted metres to be bridged."""
    n, width = score.shape
    dx = np.arange(-jump, jump+1)
    target = np.arange(width)
    index = target[:,None]+dx
    penalty = (cost*dx**2 + np.where((index < 0) | (index >= width), 1e6, 0.)).astype('f')
    np.clip(index, 0, width-1, out=index)
    prev = np.zeros(width, 'f')
    # Place both open ends in a strongly observed interval and overlap them.
    start = int(np.argmax(blur(score.max(axis=1), 20)))
    buf = np.empty((n + 80, width), 'i1')
    for i in range(-80, n+80):
        dist = prev[index] + penalty
        direction = np.argmin(dist, axis=1)
        if 0 <= i:
            buf[i] = direction-jump
        prev = dist[target,direction] - score[(i+start)%n]
    last = int(np.argmin(prev))
    result = np.empty(n, 'i4')
    for i in reversed(range(n+80)):
        if i < n:
            result[(i+start)%n] = last
        last += int(buf[i,last])
    return result


def initial(name, rgb, dist, sign):
    select = np.nonzero((dist*sign >= 1.35) & (dist*sign <= 17.8))[0][::sign]
    d = dist[select]*sign
    likelihood = ridge(rgb[:,select,:], .1)
    if name != 'spa':
        returns = np.load(SURVEY/f'guide-{name}-returns.npz')
        # Strong evidence of asphalt immediately before the first bright
        # paint ridge. Ground returns can be absent on bridge decks.
        r = returns['power'][:,select]
        confidence = blur(returns['count'][:,select],1.5)
        def at(i):
            return np.take(r,np.arange(r.shape[1])+i,axis=1,mode='clip')
        inner = (at(-5)+at(-9)+at(-14))/3
        approach = (at(1)-at(-2)).clip(-.1,.55)
        ridge_power = (r-.5*(at(-4)+at(4))).clip(-.12,.5)
        reflect = blur(.75*(r-inner).clip(-.2,.7)+.84*approach+.53*ridge_power,1.2)
        alpha = .63*(confidence/.43).clip(0,1)
        likelihood = likelihood*(1-alpha)+alpha*reflect

    # Weak search range prior, separate for the two sides. The observations
    # can move across the entire window without moving the other edge.
    typical = {'spa':5.3, 'sarthe':5, 'nordschleife':4.6, 'nurburgring24h':4.7}[name]
    cost = np.broadcast_to(.027*np.abs(d-typical), likelihood.shape).copy()
    # A first continuous paint line or strongly coloured kerb in the path
    # decreases the probability that a parallel feature beyond it is the edge.
    inside = np.maximum.accumulate(blur(likelihood, 3), axis=1)
    cost[:,9:] += np.clip(inside[:,:-9]-.38,0,.65)*.76
    coloured = (rgb[:,select,0].astype(float)-rgb[:,select,2]).clip(0,95)
    cost[:,8:] += .56*np.maximum.accumulate(blur(coloured, 4),axis=1)[:,:-8]/95
    if name=='sarthe':
        from carriageway import approach as public_edge
        mix,body,prior = public_edge(rgb[:,select],r,confidence,likelihood,d,sign)
        likelihood = (1-mix)*likelihood+mix*body
        cost = (1-mix)*cost+mix*prior
    for selection in WINDOWS.get((name, 'L' if sign > 0 else 'R'), []):
        stations, hints = np.asarray(selection).T
        j = np.arange(round(2*stations[0]), round(2*stations[-1])+1)
        distance = np.abs(d[None,:]-np.interp(.5*j,stations,hints)[:,None])
        cost[j%len(cost)] += .84*np.clip(distance-.28,0,3)
    k = walk(likelihood-cost, .068 if name=='spa' else .106, 6)
    return d[k]*sign, likelihood[np.arange(len(k)),k]


def bulk(name):
    file = SURVEY/f'guide-{name}-{PHOTOS[name]}.npz'
    if file.exists():
        z = np.load(file)
        return z['path'], z['lateral'], z['rgb']
    path = guide(name)
    d = np.arange(-180,181)*.1
    a = strip(PHOTOS[name], path, d)
    np.savez(file, path=path, lateral=d, rgb=a)
    return path,d,a


def first(name):
    path,dist,rgb = bulk(name)
    vals = {}
    for side,sign in zip('LR',(1,-1)):
        widths,quality = initial(name, rgb, dist, sign)
        print(name,side,np.percentile(widths*sign,[0,1,25,50,75,99,100]),np.percentile(quality,[5,50,95]))
        points = path + left(path)*widths[:,None]
        vals[side] = points
        vals['d'+side] = widths
        vals['q'+side] = quality
    np.savez(SURVEY/f'{name}-observed.npz',**vals)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('circuit')
    args = parser.parse_args()
    first(args.circuit)
