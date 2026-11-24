"""Path trace the inspection focus from each photograph at its original pixel scale."""
import argparse
import json
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import film_record
import gallery
import studio


def render(asset, output, views, focus=None):
    output.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(asset), import_pack_images=True)
    scene = studio.scene_setup()
    scene.render.image_settings.file_format = 'OPEN_EXR_MULTILAYER'
    scene.render.image_settings.color_depth = '16'
    scene.render.image_settings.exr_codec = 'ZIP'
    scene.view_layers[0].cycles.denoising_store_passes = True
    scene.cycles.samples = 64
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = .038
    scene.cycles.adaptive_min_samples = 6
    scene.cycles.filter_width = 1
    scene.cycles.sample_clamp_indirect = 5
    scene.render.use_persistent_data = True
    source = film_record.digest(asset)
    look = gallery.light_setup_signature(scene)
    width, height, pad = 1024, 640, 24
    fw, fh = studio.CAMERAS['frame']
    rw, rh = width + 2*pad, height + 2*pad
    for view in views:
        preset = studio.CAMERAS['views'][view]
        w, h = preset['originalPixels']
        u, v = focus[view] if focus is not None else preset['inspectionCentre']
        x = min(max(round(u*w-width/2), 0), w-width)
        y = min(max(round(v*h-height/2), 0), h-height)
        record = {'sourceGLBSHA256': source, 'camera': preset, 'originalPixels': [w,h],
                  'nativeRegion': [x,y,width,height], 'padding': pad,
                  'samples': scene.cycles.samples, 'lightingAndSampling': look}
        path = output/(view + '.exr')
        receipt = output/(view + '.crop.json')
        if path.is_file() and receipt.is_file():
            saved = json.loads(receipt.read_text())
            if saved == dict(record, exrSHA256=film_record.digest(path)):
                print('DETAIL', view, 'cached', flush=True)
                continue
        camera = studio.configure_camera(view)
        f, cx, cy = preset['lens']
        camera.data.lens = camera.data.sensor_width * f*w/fw/rw
        camera.data.shift_x = (rw/2 + x-pad - cx*w/fw)/rw
        camera.data.shift_y = (cy*h/fh - (y-pad) - rh/2)/rw
        scene.render.resolution_x, scene.render.resolution_y = rw,rh
        scene.render.resolution_percentage = 100
        pending = path.with_suffix('.partial.exr')
        scene.render.filepath = str(pending)
        bpy.ops.render.render(write_still=True)
        pending.replace(path)
        record['exrSHA256'] = film_record.digest(path)
        receipt.write_text(json.dumps(record,indent=2) + '\n')
        print('DETAIL', view, x, y, width, height, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('asset', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('views', nargs='+')
    parser.add_argument('--focus', type=Path, help='JSON file of normalized inspection centres by view')
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    render(args.asset.resolve(), args.output.resolve(), args.views,
           json.loads(args.focus.read_text()) if args.focus else None)
