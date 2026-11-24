"""Check native material crops against subregions of the complete photographic film."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from film_record import digest


def render_checks(asset, output, names, focus=None, samples=64):
    import bpy
    import studio

    output.mkdir(exist_ok=True, parents=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(asset), import_pack_images=True)
    scene = studio.scene_setup()
    scene.render.image_settings.file_format = 'OPEN_EXR_MULTILAYER'
    scene.render.image_settings.color_depth = '16'
    scene.view_layers[0].cycles.denoising_store_passes = True
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = samples <= 64
    scene.cycles.adaptive_threshold = .038
    scene.cycles.adaptive_min_samples = 6
    scene.cycles.filter_width = 1
    scene.cycles.sample_clamp_indirect = 5
    scene.render.use_border = scene.render.use_crop_to_border = True
    scene.render.use_persistent_data = True
    checksum = digest(asset)
    for name in names:
        rig = studio.CAMERAS['views'][name]
        w, h = rig['originalPixels']
        u, v = focus[name] if focus is not None else rig['inspectionCentre']
        # Include the attachment shoulder just above the default splitter focus.
        x, y = round(w*u)-96, round(h*v)-64 - (105 if name == 'front' else 0)
        width, height = 192,128
        output_file = output/(name+'.exr')
        receipt = output/(name+'.json')
        data = {'sourceGLBSHA256':checksum, 'camera':rig, 'region':[x,y,width,height], 'samples':samples}
        if receipt.exists() and output_file.exists():
            saved = json.loads(receipt.read_text())
            if saved == dict(data, exrSHA256=digest(output_file)):
                continue
        camera = studio.configure_camera(name)
        # Keep the lens on the complete 10–15K frame. Only the render border moves.
        camera.data.shift_y = (rig['lens'][2]*h/studio.CAMERAS['frame'][1]-h/2)/w
        scene.render.resolution_x, scene.render.resolution_y = w,h
        scene.render.resolution_percentage = 100
        # Blender truncates normalised frame edges to integer pixels.
        scene.render.border_min_x = (x+.25)/w
        scene.render.border_max_x = (x+width+.25)/w
        scene.render.border_min_y = (h-y-height+.25)/h
        scene.render.border_max_y = (h-y+.25)/h
        pending = output/(name+'.partial.exr')
        scene.render.filepath = str(pending)
        bpy.ops.render.render(write_still=True)
        pending.replace(output_file)
        receipt.write_text(json.dumps(dict(data, exrSHA256=digest(output_file)), indent=2)+'\n')


def compare(films, checks, output):
    import numpy as np
    import OpenEXR

    camera_file = json.loads(Path(__file__).with_name('cameras.json').read_text())
    rigs = camera_file['views']
    results = {}
    sources = set()
    for name in camera_file['reviewViews']:
        recorded = json.loads((films/(name+'.crop.json')).read_text())
        independent = json.loads((checks/(name+'.json')).read_text())
        assert recorded['sourceGLBSHA256'] == independent['sourceGLBSHA256']
        assert recorded['camera'] == independent['camera'] == rigs[name]
        sources.add(recorded['sourceGLBSHA256'])
        x,y,w,h = independent['region']
        left,top,*_ = recorded['nativeRegion']
        px,py = x-left+recorded['padding'], y-top+recorded['padding']
        assert independent['exrSHA256'] == digest(checks/(name+'.exr'))
        assert recorded['exrSHA256'] == digest(films/(name+'.exr'))
        stats = {}
        with OpenEXR.File(str(checks/(name+'.exr')),separate_channels=True) as small, OpenEXR.File(str(films/(name+'.exr')),separate_channels=True) as large:
            for group,axes in [('Denoising Albedo','RGB'),('Denoising Normal','XYZ')]:
                differences = []
                for c in axes:
                    key = 'ViewLayer.'+group+'.'+c
                    expected = small.channels()[key].pixels.astype('float32')
                    actual = large.channels()[key].pixels[py:py+h,px:px+w].astype('float32')
                    assert expected.shape == actual.shape == (h,w)
                    differences.append(np.abs(expected-actual))
                diff = np.max(differences,axis=0)
                stats[group] = {'median':float(np.median(diff)), 'p90':float(np.percentile(diff,90))}
                if stats[group]['median'] > .03 or stats[group]['p90'] > .15:
                    raise ValueError(f'{name} {group} did not reproduce the native film: {stats[group]}')
        results[name] = {'region':independent['region'], 'difference':stats}
    assert len(sources)==1
    output.write_text(json.dumps({'sourceGLBSHA256':sources.pop(),'views':results},indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action',required=True)
    render = sub.add_parser('render')
    render.add_argument('asset',type=Path)
    render.add_argument('checks',type=Path)
    render.add_argument('views',nargs='+')
    render.add_argument('--focus',type=Path,help='Normalized inspection centres used for this set of details')
    render.add_argument('--samples',type=int,default=64,help='Ray samples for the independent registration image')
    check = sub.add_parser('compare')
    check.add_argument('films',type=Path)
    check.add_argument('checks',type=Path)
    check.add_argument('output',type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else None)
    if args.action == 'render':
        render_checks(args.asset.resolve(),args.checks.resolve(),args.views,
                      json.loads(args.focus.read_text()) if args.focus else None,args.samples)
    else:
        compare(args.films,args.checks,args.output)
