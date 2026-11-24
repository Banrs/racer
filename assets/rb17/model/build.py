"""Build the editable studio master and the GLB. Invoke with Blender, see README."""
import argparse
import hashlib
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

MODEL_DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(MODEL_DIR))
import aero, body, canopy, wheels, studio, coachwork_master, check_coachwork
import forebody_stations
from package import FRONT_AXLE, REAR_AXLE, RIM_BEAD_DIAMETER

def make_asset(detail):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system='METRIC'
    groups=(body.build(detail),aero.build(),wheels.build(),canopy.build())
    bpy.context.view_layer.update()
    forebody_stations.install_cages((groups[0], groups[1], groups[3]))
    bpy.context.view_layer.update()
    objects=[ob for col in groups for ob in col.all_objects if ob.type in {'MESH','CURVE','SURFACE','FONT'}]
    for ob in objects:
        if 'rb17Role' not in ob:ob['rb17Role']='body'
    return groups,objects

def clearance(objects):
    dg=bpy.context.evaluated_depsgraph_get()
    def tree(ob):
        ev=ob.evaluated_get(dg);mesh=ev.to_mesh();mesh.calc_loop_triangles()
        bvh=BVHTree.FromPolygons([ev.matrix_world@v.co for v in mesh.vertices],
            [tuple(t.vertices) for t in mesh.loop_triangles],all_triangles=True)
        ev.to_mesh_clear();return bvh
    panels={o.name:tree(o) for o in objects if o.get('rb17WheelClearance')}
    tyres=[o for o in objects if o.name.startswith('Michelin competition slick')]
    if len(tyres)!=4 or not panels:raise ValueError('Missing wheel or panel clearance geometry')
    collisions={}
    for tyre in tyres:
        volume=tree(tyre)
        collisions[tyre['rb17Corner']]={name:len(mesh.overlap(volume)) for name,mesh in panels.items()}
    return collisions

def surface_inspection(groups,objects):
    dg=bpy.context.evaluated_depsgraph_get()
    shell=next(o for o in objects if o.name.startswith('Coachwork • faired'))
    aero_parts=[o for o in groups[1].all_objects if o.type=='MESH']
    liners=[o for o in objects if o.get('rb17WheelTub')]
    parts={o.name:check_coachwork.report(o,dg) for o in [shell,*aero_parts,*liners]}
    failures=[]
    for name,stages in parts.items():
        for stage,result in stages.items():
            faults=('looseVertices','inconsistentSharedEdges','edgesWithExcessFaces','selfIntersections')
            if name!=shell.name:faults+=('boundaryEdges',)
            if any(result[key] for key in faults):failures.append([name,stage,result])
    def tree(ob):
        ev=ob.evaluated_get(dg);mesh=ev.to_mesh()
        try:return BVHTree.FromPolygons([ev.matrix_world@v.co for v in mesh.vertices],
                                         [tuple(f.vertices) for f in mesh.polygons])
        finally:ev.to_mesh_clear()
    exterior=tree(shell)
    tub_hits={o.name:len(exterior.overlap(tree(o))) for o in liners}
    if len(tub_hits)!=2 or any(tub_hits.values()):failures.append(['front wheel tub / clamshell',tub_hits])
    fork_hits={o.name:len(exterior.overlap(tree(o))) for o in objects
               if 'wishbone' in o.name.lower() and o.get('rb17Corner') in ('FL','FR')}
    if len(fork_hits)!=4 or any(fork_hits.values()):failures.append(['front fork clearance',fork_hits])
    wing=tree(next(o for o in aero_parts if 'rolled toes' in o.name))
    fence_crossings=len(exterior.overlap(wing))
    if fence_crossings:failures.append(['front wing/paint intersection',fence_crossings])
    mounts={}
    for ob in (o for o in aero_parts if o.name.endswith('front fence stay')):
        shaft=tree(ob)
        mounts[ob.name]={'coachworkSocket':len(exterior.overlap(shaft)),'fenceSocket':len(wing.overlap(shaft))}
    if len(mounts)!=2 or any(not hits for joint in mounts.values() for hits in joint.values()):
        failures.append(['front fence connection',mounts])
    return {'parts':parts,'frontWheelTubClamshellCrossings':tub_hits,'frontWishboneCrossings':fork_hits,'frontFenceMounts':mounts,'frontWingClamshellCrossings':fence_crossings,'failures':failures}

def master_curves():
    coll=bpy.data.collections.new('Master sections • NURBS construction')
    bpy.context.scene.collection.children.link(coll)
    for s in coachwork_master.STATIONS:
        curve=bpy.data.curves.new(f'Transverse master at {s:.3f} m','CURVE')
        curve.dimensions='3D';curve.resolution_u=20
        spline=curve.splines.new('NURBS');spline.points.add(8)
        for cv,p in zip(spline.points,forebody_stations.installed_section(s)):cv.co=(*p,1)
        spline.order_u=4;spline.use_endpoint_u=True
        obj=bpy.data.objects.new(curve.name,curve);coll.objects.link(obj)
    coll.hide_render=True;coll.hide_viewport=True
    return forebody_stations.installed_net()

def add_studio(objects):
    before=set(bpy.data.objects)
    studio.scene_setup()
    col=bpy.data.collections.new('Studio • presentation only')
    bpy.context.scene.collection.children.link(col)
    for ob in set(bpy.data.objects)-before:
        for old in list(ob.users_collection):old.objects.unlink(ob)
        col.objects.link(ob)
    studio.configure_camera('hero')
    scene=bpy.context.scene;scene.render.resolution_x=1920;scene.render.resolution_y=1080
    scene.render.resolution_percentage=100;scene.cycles.samples=64
    scene.world.color=(.13,.15,.19)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=='VIEW_3D':
                sp=area.spaces.active;sp.region_3d.view_distance=5.8
                sp.region_3d.view_location=(0,0,.43)
                sp.region_3d.view_rotation=scene.camera.rotation_euler.to_quaternion()
                sp.region_3d.view_perspective='PERSP'
                sp.shading.light='STUDIO';sp.shading.color_type='MATERIAL';sp.shading.show_shadows=True
                sp.overlay.show_overlays=False
    for o in bpy.context.selected_objects:o.select_set(False)
    for o in objects:o.select_set(True)
    bpy.context.view_layer.objects.active=next(o for o in objects if o.name.startswith('Coachwork • faired'))

def embed_authoring_source(scene,glb):
    for path in [*sorted(MODEL_DIR.glob('*.py')),MODEL_DIR/'compact_glb.mjs',MODEL_DIR/'cameras.json',*sorted(MODEL_DIR.glob('*-focus.json'))]:
        text=bpy.data.texts.get(path.name) or bpy.data.texts.new(path.name)
        text.clear();text.write(path.read_text())
    scene['DistributedGLBSHA256']=hashlib.sha256(glb.read_bytes()).hexdigest()

def export(out,stage):
    out.mkdir(parents=True,exist_ok=True)
    groups,objects=make_asset(stage!='surface')
    check=clearance(objects)
    (out/'wheel-clearance.json').write_text(json.dumps(check,indent=2))
    if stage=='final' and any(n for parts in check.values() for n in parts.values()):
        raise ValueError(f'Tyre/coachwork interference: {check}')
    if stage=='surface':
        add_studio(objects)
        bpy.ops.wm.save_as_mainfile(filepath=str(out/'rb17-surface-review.blend'),compress=True)
        return
    topology=surface_inspection(groups,objects)
    (out/'coachwork-topology.json').write_text(json.dumps(topology,indent=2))
    if stage=='final' and topology['failures']:
        raise ValueError(f"Surface inspection failed: {topology['failures']}")
    net=master_curves()
    (out/'rb17-master-net.json').write_text(json.dumps(net,separators=(',',':')))
    add_studio(objects)
    scene=bpy.context.scene
    scene['Subject']='2026 Red Bull RB17 • silver final-design, track slick configuration'
    scene['WheelbaseMetres']=REAR_AXLE-FRONT_AXLE
    scene['NominalRimBeadMetres']=RIM_BEAD_DIAMETER
    scene['UpdateOrder']='package.py → cockpit_package.py and coachwork_master.py → body / sidepod / canopy / aero / wheels → build.py → validate + pack_alpenglow → studio renders'
    with TemporaryDirectory(dir=out) as temp:
        raw=Path(temp)/'authoring.glb'
        packed=Path(temp)/'indexed.glb'
        bpy.ops.export_scene.gltf(filepath=str(raw),export_format='GLB',
            use_selection=True,export_apply=True,export_yup=True,export_extras=True,
            export_materials='EXPORT',export_animations=False,export_cameras=False,
            export_lights=False,export_normals=True,export_tangents=True)
        subprocess.run(['node',str(MODEL_DIR/'compact_glb.mjs'),str(raw),str(packed)],check=True)
        packed.replace(out/'rb17.glb')
    embed_authoring_source(scene,out/'rb17.glb')
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(out/'rb17-master.blend'),compress=True)
    print('CLEARANCE',json.dumps(check),flush=True)
    print('OUTPUT',out,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=MODEL_DIR.parent/'dist'/'assets')
    parser.add_argument('--stage',choices=['surface','audit','final'],default='final')
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    export(args.output.resolve(),args.stage)
