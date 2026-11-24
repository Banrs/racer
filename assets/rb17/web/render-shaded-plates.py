"""Render the complete model at each original photographic pixel size with the orbit studio.

Use the same GLB, camera and HDR as the interactive viewer. Each tile has a
border for antialiasing and transmissive materials. Verify joins with separate
renders centred on the tile seams before releasing a plate.
"""
import argparse
import base64
from functools import partial
import hashlib
import http.server
import io
import json
from pathlib import Path
import threading
import time

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

Image.MAX_IMAGE_PIXELS=None

def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self,*args):
        pass

def render_tile(page, view, rect):
    data=page.evaluate('''async ({view,rect})=>{
        await import('./assets/orbit.js');
        const RB17Orbit = window.RB17Orbit;
        const [x,y,width,height] = rect;
        const canvas = document.createElement('canvas');
        canvas.width=width; canvas.height=height;
        await RB17Orbit.drawMaterialCrop(canvas,view,{x,y,width,height},()=>true);
        return canvas.toDataURL('image/png').split(',')[1];
    }''',{'view':view,'rect':rect})
    with Image.open(io.BytesIO(base64.b64decode(data))) as tile:
        assert tile.size==tuple(rect[2:])
        return tile.convert('RGB')

def render(site, directory, views, chromium):
    assets=site/'assets'; info=json.loads((assets/'camera-info.json').read_text())
    directory.mkdir(parents=True,exist_ok=True)
    tile_size=1792;guard=72
    reference={'sourceGLBSHA256':checksum(assets/'rb17.glb'),'environmentSHA256':checksum(assets/'studio-lights.hdr'),
               'rendererSHA256':checksum(assets/'orbit.js'),'tileInterior':tile_size,'border':guard}
    with http.server.ThreadingHTTPServer(('127.0.0.1',0),partial(QuietHandler,directory=site)) as srv, sync_playwright() as pw:
        threading.Thread(target=srv.serve_forever,daemon=True).start()
        browser=pw.chromium.launch(executable_path=chromium,headless=True,args=['--no-sandbox','--use-gl=angle',
                '--use-angle=swiftshader','--enable-unsafe-swiftshader','--force-color-profile=srgb'])
        page=browser.new_page(viewport={'width':720,'height':480});page.set_default_timeout(150000)
        page.goto(f'http://127.0.0.1:{srv.server_port}/')
        for view in views:
            rig=info['views'][view];width,height=rig['originalPixels']
            key={**reference,'camera':rig,'pixels':[width,height]}
            token=hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()
            cache=directory/'tiles'/view/token;cache.mkdir(parents=True,exist_ok=True)
            frame=Image.new('RGB',(width,height))
            for y in range(0,height,tile_size):
                for x in range(0,width,tile_size):
                    tw=min(tile_size,width-x);th=min(tile_size,height-y)
                    path=cache/f'{x}-{y}.png'
                    if not path.is_file():
                        tile=render_tile(page,view,[x-guard,y-guard,tw+2*guard,th+2*guard])
                        tile=tile.crop((guard,guard,guard+tw,guard+th));tmp=path.with_suffix('.pending.png');tile.save(tmp,compress_level=1);tmp.replace(path)
                    with Image.open(path) as tile:frame.paste(tile,(x,y))
                print(view,'rows',y+th,'of',height,flush=True)
            seams=[]
            for y in range(tile_size,height,tile_size):
                for x in range(tile_size,width,tile_size):
                    sx=min(x,width-96);sy=min(y,height-80)
                    tile=render_tile(page,view,[sx-96-guard,sy-80-guard,192+2*guard,160+2*guard])
                    observed=np.asarray(tile.crop((guard,guard,guard+192,guard+160)),dtype=float)
                    existing=np.asarray(frame.crop((sx-96,sy-80,sx+96,sy+80)),dtype=float)
                    error=np.max(abs(observed-existing),axis=2)
                    seams.append({'centre':[sx,sy],'withinFourLevels':float(np.mean(error<=4)),'p95':float(np.percentile(error,95))})
            output=directory/(view+'.jpg');frame.save(output,quality=97,subsampling=0,optimize=True)
            record={**key,'fileSHA256':checksum(output),'independentSeamChecks':seams}
            (directory/(view+'.json')).write_text(json.dumps(record,indent=2)+'\n')
            print(view,'complete',output.stat().st_size,'bytes',min(s['withinFourLevels'] for s in seams),'minimum seam agreement',flush=True)
        browser.close();srv.shutdown()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('site',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('views',nargs='+');parser.add_argument('--chromium',default=None)
    args=parser.parse_args();render(args.site.resolve(),args.output.resolve(),args.views,args.chromium)
