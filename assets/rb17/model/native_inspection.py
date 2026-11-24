"""Render the delivered surface at each original photograph's pixel scale.

Tile cameras are off-axis crops of one physical camera. A world-space bounding
box excludes empty tiles from the neutral-light render. Pixels inside the box
are rasterised from the imported mesh. No edge strokes or screen traces.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
from mathutils import Vector
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parent))
import studio
Image.MAX_IMAGE_PIXELS=None

def surface_scene(asset):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(asset),import_pack_images=True)
    scene=bpy.context.scene
    scene.render.engine='BLENDER_WORKBENCH'
    scene.render.film_transparent=True
    scene.render.image_settings.file_format='PNG'
    scene.render.image_settings.color_mode='RGBA'
    scene.render.image_settings.compression=12
    scene.view_settings.view_transform='Standard'
    scene.display.render_aa='5'
    style=scene.display.shading
    style.light='STUDIO';style.studio_light='paint.sl';style.color_type='MATERIAL'
    style.show_object_outline=False;style.show_cavity=False
    style.show_shadows=False;style.show_specular_highlight=True
    neutral={'PAINT':(.49,.53,.57),'RUBBER':(.059,.066,.077),
             'BODY':(.15,.164,.179),'CARBON':(.13,.145,.164),
             'GLASS':(.12,.164,.20),'METAL':(.39,.41,.45),
             'HEADLIGHT':(.77,.78,.80),'TAILLIGHT':(.45,.12,.12)}
    for mat in bpy.data.materials:
        zone=mat.get('rb17Zone','').upper()
        rgb=neutral.get(zone)
        # The native wheel builder uses role metadata on its nodes. Preserve
        # those material distinctions when Workbench omits the texture maps.
        if mat.name.startswith('Wheel ·'):
            wheel=mat.name.casefold()
            if 'rubber' in wheel:rgb=(.033,.038,.045)
            elif 'machined' in wheel or 'steel' in wheel:rgb=(.32,.35,.38)
            elif 'friction' in wheel:rgb=(.125,.131,.138)
            else:rgb=(.068,.077,.089)
        if rgb is None:
            c=mat.diffuse_color[:3];rgb=tuple(.060+.84*v for v in c)
        mat.diffuse_color=(*rgb,1)
        mat.roughness=.29 if zone in ('PAINT','GLASS','METAL') else .43
        mat.metallic=.35 if zone in ('PAINT','METAL') else .07
    corners=[o.matrix_world@Vector(v) for o in scene.objects if o.type=='MESH' for v in o.bound_box]
    cd=bpy.data.cameras.new('Native pixel inspection');cam=bpy.data.objects.new(cd.name,cd)
    scene.collection.objects.link(cam);scene.camera=cam;cd.clip_start=.025;cd.clip_end=150.
    return scene,corners

def projected_window(cam,points,fx,cx,cy,width,height):
    inverse=cam.matrix_world.inverted()
    q=[inverse@v for v in points]
    loc=[(cx+fx*v.x/(-v.z),cy-fx*v.y/(-v.z)) for v in q if v.z<-.03]
    if not loc:raise ValueError('Empty camera frustum')
    xx,yy=zip(*loc);pad=8
    return (max(0,math.floor(min(xx))-pad),max(0,math.floor(min(yy))-pad),
            min(width,math.ceil(max(xx))+pad),min(height,math.ceil(max(yy))+pad))

def render_view(scene,points,key,output):
    info=studio.CAMERAS['views'][key]
    w,h=info['originalPixels'];rw,rh=studio.CAMERAS['frame']
    cam=studio.configure_camera(key);bpy.context.view_layer.update()
    f,cx,cy=info['lens'];fx=f*w/rw;cx*=w/rw;cy*=h/rh
    l,t,r,b=projected_window(cam,points,fx,cx,cy,w,h)
    result=Image.new('RGB',(w,h),(128,140,151))
    # A fixed tile maximum keeps peak memory independent of the source plate.
    with TemporaryDirectory() as temp:
        tilefile=Path(temp)/'surface.png'
        for y in range(t,b,2048):
            hh=min(b-y,2048)
            for x in range(l,r,3072):
                ww=min(r-x,3072)
                cam.data.lens=36.*fx/ww
                cam.data.shift_x=(ww*.5-(cx-x))/ww
                cam.data.shift_y=((cy-y)-hh*.5)/ww
                scene.render.resolution_x=ww;scene.render.resolution_y=hh
                scene.render.resolution_percentage=100;scene.render.filepath=str(tilefile)
                bpy.ops.render.render(write_still=True)
                with Image.open(tilefile) as tile:
                    rgba=tile.convert('RGBA')
                    result.paste(rgba.convert('RGB'),(x,y),rgba.getchannel('A'))
        file=output/(key+'.jpg');result.save(file,'JPEG',quality=97,subsampling=0,optimize=True)
    return {'pixels':[w,h],'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),
            'camera':{k:info[k] for k in ('eye','target','up','lens')}}

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('asset',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('views',nargs='+')
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    args.output.mkdir(parents=True,exist_ok=True)
    scene,points=surface_scene(args.asset)
    manifest={'sourceSHA256':hashlib.sha256(args.asset.read_bytes()).hexdigest(),'views':{}}
    for view in args.views:
        manifest['views'][view]=render_view(scene,points,view,args.output)
        (args.output/'inspection.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print('NATIVE',view,manifest['views'][view]['pixels'],flush=True)
