"""Render the distributed GLB in Cycles. All cameras see the same re-imported file."""
import argparse,hashlib,json,sys
from pathlib import Path
import bpy
DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(DIR))
import studio
import film_record

def light_setup_signature(scene):
    digest=hashlib.sha256((DIR/'studio.py').read_bytes())
    light=scene.world.node_tree.nodes.get('Environment Texture').image
    digest.update(light.packed_file.data)
    options=('adaptive_threshold','adaptive_min_samples','use_adaptive_sampling','max_bounces',
             'diffuse_bounces','glossy_bounces','sample_clamp_indirect','filter_width')
    digest.update(json.dumps({k:getattr(scene.cycles,k) for k in options},sort_keys=True).encode())
    return digest.hexdigest()


def render_tiles(scene, asset, directory, view):
    # Every tile retains the full camera film gate. Cropping the render after
    # projection preserves pixel centres, lens perspective, and world lighting.
    identifier = {
        'source': hashlib.sha256(asset.read_bytes()).hexdigest(),
        'camera': studio.CAMERAS['views'][view],
        'lightingAndSampling': light_setup_signature(scene),
        'resolution': [scene.render.resolution_x, scene.render.resolution_y],
        'samples': scene.cycles.samples,
        'grid': [4, 4],
    }
    key = hashlib.sha256(json.dumps(identifier, sort_keys=True).encode()).hexdigest()
    tiles = directory / view / key
    tiles.mkdir(exist_ok=True, parents=True)
    (tiles/'render.json').write_text(json.dumps(identifier, indent=2) + '\n')
    scene.render.use_border = scene.render.use_crop_to_border = True
    scene.render.use_persistent_data = True
    for row in range(4):
        for column in range(4):
            output = tiles / f'{row}-{column}.exr'
            if output.is_file():
                continue
            scene.render.border_min_x, scene.render.border_max_x = column/4, (column+1)/4
            scene.render.border_min_y, scene.render.border_max_y = 1-(row+1)/4, 1-row/4
            pending = tiles / f'{row}-{column}.partial.exr'
            scene.render.filepath = str(pending)
            bpy.ops.render.render(write_still=True)
            pending.replace(output)
            print('TILE', view, row, column, flush=True)
    print('TILED', view, tiles, flush=True)


def run(asset,directory,cameras,tiles=False):
    directory.mkdir(parents=True,exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(asset),import_pack_images=True)
    scene=studio.scene_setup()
    scene.render.image_settings.file_format='OPEN_EXR_MULTILAYER'
    scene.render.image_settings.color_depth='16'
    scene.render.image_settings.exr_codec='ZIP'
    scene.view_layers[0].cycles.denoising_store_passes=True
    scene.cycles.use_adaptive_sampling=True
    scene.cycles.adaptive_threshold=.052
    scene.cycles.adaptive_min_samples=5
    scene.cycles.filter_width=1.
    scene.cycles.sample_clamp_indirect=5.
    for key in cameras:
        preview=key=='check'
        w,h,samples=(3840,2160,16) if preview else (3840,2160,36)
        studio.configure_camera('hero' if preview else key)
        scene.render.resolution_x=w;scene.render.resolution_y=h;scene.render.resolution_percentage=100
        scene.cycles.samples=samples
        if tiles:
            render_tiles(scene,asset,directory,'hero' if preview else key)
            continue
        scene.render.filepath=str(directory/(key+'.exr'))
        bpy.ops.render.render(write_still=True)
        film_record.record_film(directory/(key+'.exr'),film_record.digest(asset),
            studio.CAMERAS['views']['hero' if preview else key],w,h,samples,light_setup_signature(scene))
        print('RENDERED',key,w,h,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    p.add_argument('cameras',nargs='+',choices=['check',*studio.CAMERAS['reviewViews']])
    p.add_argument('--tiles',action='store_true',help='Save resumable quarter-frame crops for offline assembly')
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);run(a.source.resolve(),a.output.resolve(),a.cameras,a.tiles)
