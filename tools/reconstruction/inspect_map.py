"""Review survey observations, traces and control point choices in the source CRS."""
import argparse
import numpy as np
from PIL import Image, ImageDraw
from orthophoto import sample
from route import guide
from sources import CACHE

CHECKS = CACHE / 'checks'
CHECKS.mkdir(exist_ok=True, parents=True)


def plan(photo, bounds, name, lines=(), tick=20, scale=5, pins=()):
    west, south, east, north = bounds
    u = np.arange(west, east, 1/scale) + .5/scale
    v = np.arange(north, south, -1/scale) - .5/scale
    pts = np.stack(np.meshgrid(u, v), axis=-1)
    img = Image.fromarray(sample(photo, pts, missing=True))
    pen = ImageDraw.Draw(img, 'RGBA')
    for ix in np.arange(west, east, tick):
        x = (ix-west)*scale
        pen.line((x,0,x,len(v)), fill=(255,255,255,72))
        pen.text((x+1,0), str(ix % 1000), fill='white', stroke_width=1, stroke_fill='black')
    for iy in np.arange(north, south, -tick):
        y = (north-iy)*scale
        pen.line((0,y,len(u),y), fill=(255,255,255,72))
        pen.text((0,y+1), str(iy % 1000), fill='white', stroke_width=1, stroke_fill='black')
    for path, col in lines:
        xy = (np.asarray(path)-[west,north])*[scale,-scale]
        pen.line([tuple(p) for p in xy], fill=col, width=1)
    for i,pt in pins:
        x,y = (np.array(pt)-[west,north])*[scale,-scale]
        pen.ellipse((x-2,y-2,x+2,y+2),fill='orange')
        pen.text((x+1,y+1),str(i),fill='white',stroke_width=1,stroke_fill='black')
    img.save(CHECKS/f'{name}.jpg',quality=96,subsampling=0)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('photo')
    ap.add_argument('station',type=float)
    ap.add_argument('width',type=int,nargs='?',default=180)
    ap.add_argument('height',type=int,nargs='?',default=120)
    ap.add_argument('scale',type=float,nargs='?',default=5.)
    a=ap.parse_args()
    c=guide(a.name)
    idx=round(a.station*2)
    u,v = (np.round((c[idx]-[a.width/2,a.height/2])/10)*10).astype(int)
    r=np.arange(idx-800,idx+800)
    pins=[(i/2,c[i%len(c)]) for i in r if i%40==0]
    print(u,v,u+a.width,v+a.height)
    plan(a.photo, [u,v,u+a.width,v+a.height], 'detail', [(c[r%len(c)],'#ff4077')], tick=10,
         scale=a.scale,pins=pins)
