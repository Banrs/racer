"""Measure paint contrast directly from the airborne laser returns.

Bin in search coordinates only, with different kernels along and across the
course. The reflectance and the photograph see different things under trees,
in shade and at the junctions. Keep the two sources separate.
"""
import sys
import numpy as np
from scipy.ndimage import gaussian_filter
from sources import SURVEY
from points import vicinity, COUNTRY
from route import guide, left


def laser_strip(name, path, half=18):
    n = len(path)
    N = left(path)
    T = np.column_stack((N[:,1],-N[:,0]))
    width = 2*half*10+1
    total = np.zeros((n,width),'f')
    count = np.zeros_like(total)
    for b, i in vicinity(name,path,half+.15,classes=(2,11,17)):
        v = b[:,:2]-path[i]
        d = (v*N[i]).sum(1)
        hit = np.rint((d+half)*10).astype(int).clip(0,width-1)
        idx = (i+np.rint((v*T[i]).sum(1)*2).astype(int))%n
        if COUNTRY[name]=='fr':
            power = (b[:,4]-110)/540
        else:
            power = (b[:,4]+9.75)/9
        np.add.at(count,(idx,hit),1.)
        np.add.at(total,(idx,hit),power.clip(-.45,1.32))
    def kernel(data):
        return gaussian_filter(data,(.945,1.1),mode=('wrap','nearest'))
    scale = kernel(count)
    return kernel(total)/scale.clip(.025), scale


def acquire(name):
    path = guide(name)
    power,count = laser_strip(name,path)
    print(name,'relative power',np.percentile(power,[0,5,10,50,80,90,98,100]),
          'return density',np.percentile(count[:,168:192],[0,1,10,90,100]),flush=True)
    np.savez(SURVEY/f'guide-{name}-returns.npz', path=path, lateral=.1*np.arange(-180,181),
             power=power, count=count, rgb=np.repeat((power*210+43).clip(0,255).astype('u1')[:,:,None],3,axis=2))


if __name__=='__main__':
    for name in sys.argv[1:]:
        acquire(name)
