"""A smooth analytic photographic studio environment, stored as RGBE radiance."""
from pathlib import Path
import numpy as np

def build(path):
    w,h=1024,512
    phi=(np.arange(w)+.5)*2*np.pi/w-np.pi;lat=np.pi/2-(np.arange(h)+.5)*np.pi/h
    x=np.cos(lat)[:,None]*np.cos(phi);y=np.cos(lat)[:,None]*np.sin(phi);z=np.broadcast_to(np.sin(lat)[:,None],x.shape)
    vec=np.stack((x,y,z),axis=2);light=np.zeros_like(vec)
    def smooth(t):
        t=np.clip(t,0.,1.);return t*t*(3-2*t)
    upper=smooth((z+.035)/.80)
    base=np.array((.021,.026,.038))+upper[:,:,None]*np.array((.215,.248,.295))
    base+=smooth((-z-.075)/.55)[:,:,None]*np.array((.040,.048,.058))
    def bank(direction,horizontal,hw,hh,feather,tint):
        normal=np.array(direction,dtype=float);normal/=np.linalg.norm(normal)
        axis=np.array(horizontal,dtype=float);axis-=normal*np.dot(axis,normal);axis/=np.linalg.norm(axis)
        vaxis=np.cross(normal,axis);n=np.einsum('ijk,k->ij',vec,normal)
        u=np.abs(np.einsum('ijk,k->ij',vec,axis))/np.maximum(.01,n)
        v=np.abs(np.einsum('ijk,k->ij',vec,vaxis))/np.maximum(.01,n)
        energy=(1-smooth((u/hw-(1-feather))/feather))*(1-smooth((v/hh-(1-feather))/feather))*(n>0)
        light[:]+=energy[:,:,None]*np.array(tint)
    bank((-.16,-.38,.92),(1,0,0),2.30,.91,.72,(1.75,1.92,2.20))
    bank((.15,.82,.56),(1,0,0),1.75,.64,.80,(1.75,1.94,2.20))
    bank((-.88,.17,.38),(0,1,0),.99,.62,.95,(.44,.54,.66))
    bank((.87,-.26,.49),(0,1,0),.86,.70,.85,(.90,.95,1.13))
    bank((-.17,-.99,.16),(1,0,0),1.62,.18,.84,(.17,.22,.33))
    bank((-.58,-.81,-.023),(0,1,0),.29,.11,.94,(.018,.029,.15))
    rgb=base+light
    maximum=np.maximum(rgb.max(axis=2),1.e-16);m,e=np.frexp(maximum)
    rgbe=np.empty((h,w,4),np.uint8)
    rgbe[:,:,:3]=(rgb*(m*256/maximum)[:,:,None]).clip(0,255).astype(np.uint8);rgbe[:,:,3]=e+128
    with Path(path).open('wb') as out:
        out.write(f'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n'.encode())
        for row in rgbe:
            out.write(bytes((2,2,w//256,w%256)))
            for ch in row.T:
                for i in range(0,w,127):
                    values=ch[i:i+127];out.write(bytes((len(values),)));out.write(values.tobytes())
if __name__=='__main__':
    import sys
    build(sys.argv[1])
