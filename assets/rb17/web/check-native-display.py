"""Check real Chromium screenshot pixels against the original images in the sidepod preview."""
import argparse
import functools
import hashlib
import http.server
import io
import json
import math
import threading
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from PIL import Image, ImageCms
from playwright.sync_api import sync_playwright


class StaticFiles(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def compare(screen, image, path, density):
    rect = image.evaluate('''node => {
        const a = node.getBoundingClientRect(), b = node.parentElement.getBoundingClientRect();
        return [a.x, a.y, a.width, a.height, Math.max(a.left,b.left), Math.max(a.top,b.top),
                Math.min(a.right,b.right), Math.min(a.bottom,b.bottom)];
    }''')
    x,y,width,height,left,top,right,bottom = rect
    w,h = min(240,math.floor((right-left)*density)-12), min(145,math.floor((bottom-top)*density)-12)
    x0,y0 = round((left+right)*density/2-w/2), round((top+bottom)*density/2-h/2)
    sx,sy = round(x0-x*density), round(y0-y*density)
    with Image.open(path) as native:
        assert abs(width*density-native.width)<.04 and abs(height*density-native.height)<.04
        crop = native.crop((sx,sy,sx+w,sy+h)).convert('RGB')
        if native.info.get('icc_profile'):
            source = ImageCms.ImageCmsProfile(io.BytesIO(native.info['icc_profile']))
            crop = ImageCms.profileToProfile(crop,source,ImageCms.createProfile('sRGB'),outputMode='RGB')
    target = np.asarray(crop,dtype=np.int16)
    actual = np.asarray(screen.crop((x0,y0,x0+w,y0+h)),dtype=np.int16)
    difference = np.abs(actual-target).max(axis=2)
    result = {'pixels':w*h,'exact':int((difference==0).sum()),'median':float(np.median(difference)),
              'withinFour':float(np.mean(difference<=4))}
    assert result['median']<=1 and result['withinFour']>=.96, (path,result)
    return result


def run(dist, route, views, densities, chromium, checkpoint=None):
    Image.MAX_IMAGE_PIXELS=None
    results={}
    base=dist/route.strip('/')
    signature=hashlib.sha256()
    for name in ('index.html','studio.js','assets/camera-info.json','assets/inspection/inspection.json',
                 'assets/material-details/regions.json','assets/reference-crops/sources.json'):
        signature.update((base/name).read_bytes())
    identity=signature.hexdigest()
    prior={}
    if checkpoint and checkpoint.is_file():
        saved=json.loads(checkpoint.read_text())
        if saved['previewSHA256']==identity:prior=saved['checks']
    handler=functools.partial(StaticFiles,directory=dist)
    with http.server.ThreadingHTTPServer(('127.0.0.1',0),handler) as server, sync_playwright() as pw:
        threading.Thread(target=server.serve_forever,daemon=True).start()
        browser=pw.chromium.launch(executable_path=chromium,headless=True,args=['--no-sandbox','--force-color-profile=srgb'])
        for density in densities:
            viewport={'width':391,'height':848} if density==3 else {'width':1071,'height':825}
            context=browser.new_context(viewport=viewport,device_scale_factor=density)
            for key in views:
                prefix=f'{key}/{density}/'
                cached={k:v for k,v in prior.items() if k.startswith(prefix)}
                if len(cached)==6:
                    results.update(cached)
                    continue
                page=context.new_page()
                page.set_default_timeout(150000)
                url=f'http://127.0.0.1:{server.server_port}/{route.strip("/")}/?view={key}&inspect=1'
                page.goto(url,wait_until='domcontentloaded')
                for mode in ('surface','trace','shaded'):
                    if mode!='surface':page.locator('#inspection-'+mode).click()
                    page.wait_for_function("document.querySelector('#comparison').open && [...document.querySelectorAll('.inspection-pane img')].every(i=>i.complete&&i.naturalWidth)")
                    page.evaluate('() => new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)))')
                    screen=Image.open(io.BytesIO(page.screenshot(timeout=150000))).convert('RGB')
                    for selector in ('#compare-model','#compare-source'):
                        image=page.locator(selector)
                        path=dist/urlsplit(image.evaluate('e=>e.src')).path.lstrip('/')
                        result=compare(screen,image,path,density)
                        results[f'{key}/{density}/{mode}/{selector[9:]}']=result
                page.close()
                if checkpoint:
                    prior.update({k:v for k,v in results.items() if k.startswith(prefix)})
                    temporary=checkpoint.with_suffix('.tmp')
                    temporary.write_text(json.dumps({'previewSHA256':identity,'checks':prior})+'\n')
                    temporary.replace(checkpoint)
            context.close()
        browser.close();server.shutdown()
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dist',type=Path,help='Static site root containing the sidepod route')
    parser.add_argument('--route',default='sidepod')
    parser.add_argument('--views',nargs='+',default=['hero','profile','top','detail'])
    parser.add_argument('--density',nargs='+',type=float,default=[1,2,3])
    parser.add_argument('--chromium',help='Path to a Chromium executable, or use Playwright’s installation')
    parser.add_argument('--checkpoint',type=Path,help='Resume completed view and density checks for the same preview')
    config=parser.parse_args()
    print(json.dumps(run(config.dist.resolve(),config.route,config.views,config.density,config.chromium,config.checkpoint),indent=2))
