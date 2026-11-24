"""Physical strip-light studio and registered full-frame photographic camera rigs."""
import json
from math import sin,cos,tau,pi
from pathlib import Path
import bpy
from mathutils import Vector,Matrix
CAMERAS=json.loads((Path(__file__).parent/'cameras.json').read_text())

def aim(ob,target):
    ob.rotation_euler=(Vector(target)-ob.location).to_track_quat('-Z','Y').to_euler()

def area(name,loc,target,power,size,width,color,axis=None):
    light=bpy.data.lights.new(name,'AREA');light.energy=power
    light.shape='RECTANGLE';light.size=size;light.size_y=width;light.color=color
    ob=bpy.data.objects.new(name,light);bpy.context.scene.collection.objects.link(ob);ob.location=loc;aim(ob,target)
    if axis:
        n=(ob.location-Vector(target)).normalized()
        u=Vector(axis);u=(u-n*u.dot(n)).normalized()
        ob.rotation_euler=Matrix([u,n.cross(u),n]).transposed().to_euler()
    return ob

def gallery_cove(scene):
    sections=[(.006,-.006),(4,-.006),(11,-.006),(23,-.006)]
    sections.extend((23+5*sin(i*pi/40),5*(1-cos(i*pi/40))-.006) for i in range(1,21))
    sections.extend([(28,13),(28,30)])
    verts=[(r*cos(tau*j/128),r*sin(tau*j/128),z) for r,z in sections for j in range(128)]
    faces=[(i*128+j,(i+1)*128+j,(i+1)*128+(j+1)%128,i*128+(j+1)%128)
           for i in range(len(sections)-1) for j in range(128)]
    faces.append(tuple(range(128)))
    mesh=bpy.data.meshes.new('Continuous studio floor and cyc');mesh.from_pydata(verts,[],faces);mesh.update()
    floor=bpy.data.objects.new('Studio • lacquered floor and lit cyc',mesh);scene.collection.objects.link(floor)
    for face in mesh.polygons:face.use_smooth=True
    mat=bpy.data.materials.new('Studio • blue graphite floor / graduating wall');mat.use_nodes=True
    nt=mat.node_tree;node=nt.nodes.new;link=nt.links.new
    surf=nt.nodes.get('Principled BSDF');surf.inputs['Base Color'].default_value=(.014,.018,.026,1)
    surf.inputs['Roughness'].default_value=.22;surf.inputs['Metallic'].default_value=.16
    surf.inputs['Coat Weight'].default_value=.115;surf.inputs['Coat Roughness'].default_value=.25
    # A graduated scrim drives the distant cyclorama. It also appears in the
    # silver and floor reflections, just as a real lit background would.
    geo=node('ShaderNodeNewGeometry');sep=node('ShaderNodeSeparateXYZ');link(geo.outputs['Position'],sep.inputs[0])
    angle=node('ShaderNodeMath');angle.operation='ARCTAN2';link(sep.outputs['Y'],angle.inputs[0]);link(sep.outputs['X'],angle.inputs[1])
    mp=node('ShaderNodeMapRange');mp.inputs[1].default_value=-pi;mp.inputs[2].default_value=pi;link(angle.outputs[0],mp.inputs[0])
    ramp=node('ShaderNodeValToRGB');cr=ramp.color_ramp;cr.interpolation='EASE'
    colors=[(0,(.039,.050,.079)),(.24,(.064,.093,.16)),(.46,(.030,.045,.072)),
            (.485,(.034,.052,.082)),(.497,(.127,.186,.27)),(.512,(.54,.77,1.03)),
            (.525,(1.08,1.46,1.94)),(.604,(1.12,1.48,1.94)),(.634,(.64,.88,1.20)),
            (.664,(.19,.283,.42)),(.690,(.029,.043,.085)),(.708,(.011,.019,.049)),
            (.720,(.043,.066,.112)),(.739,(.62,.84,1.13)),(.752,(.31,.43,.59)),
            (.792,(.020,.032,.062)),(.83,(.030,.042,.071)),(.874,(1.55,1.92,2.24)),
            (.91,(.72,.94,1.27)),(.94,(.25,.38,.53)),(.971,(.017,.028,.045)),(1,(.039,.050,.079))]
    cr.elements.remove(cr.elements[1])
    for i,(at,rgb) in enumerate(colors):
        e=cr.elements[0] if i==0 else cr.elements.new(at);e.position=at;e.color=(*rgb,1)
    link(mp.outputs[0],ramp.inputs[0])
    em=node('ShaderNodeEmission');link(ramp.outputs[0],em.inputs[0]);em.inputs[1].default_value=1.28
    r=node('ShaderNodeVectorMath');r.operation='LENGTH';link(geo.outputs['Position'],r.inputs[0])
    fade=node('ShaderNodeMapRange');fade.interpolation_type='SMOOTHSTEP'
    fade.inputs[1].default_value=10;fade.inputs[2].default_value=25;link(r.outputs['Value'],fade.inputs[0])
    m=node('ShaderNodeMixShader');link(fade.outputs[0],m.inputs[0]);link(surf.outputs[0],m.inputs[1]);link(em.outputs[0],m.inputs[2])
    link(m.outputs[0],nt.nodes.get('Material Output').inputs['Surface'])
    floor.data.materials.append(mat)

def scene_setup():
    scene=bpy.context.scene;scene.render.engine='CYCLES'
    scene.cycles.use_denoising=False;scene.cycles.samples=30
    scene.cycles.max_bounces=7;scene.cycles.diffuse_bounces=2;scene.cycles.glossy_bounces=5
    scene.render.film_transparent=False
    scene.world=bpy.data.worlds.new('Studio • reflected steel');scene.world.use_nodes=True
    env=scene.world.node_tree;bg=env.nodes.get('Background')
    light_texture=Path(__file__).resolve().parent.parent/'dist/assets/studio-lights.hdr'
    if not light_texture.exists():
        import tempfile,lighting_map
        light_texture=Path(tempfile.gettempdir())/'rb17-photographic-studio.hdr'
        lighting_map.build(light_texture)
    tex=env.nodes.new('ShaderNodeTexEnvironment');tex.image=bpy.data.images.load(str(light_texture));tex.image.pack()
    env.links.new(tex.outputs['Color'],bg.inputs['Color']);bg.inputs['Strength'].default_value=.83
    gallery_cove(scene)
    area('01 • ceiling silk',(-.7,-2.5,5.6),(0,0,.45),115,9.3,4.95,(.88,.94,1),(1,0,0))
    area('02 • body highlight',(.45,3.50,3.35),(.10,0,.45),104,7.7,2.45,(.83,.92,1),(1,0,0))
    area('03 • wheel softbox',(-.10,-4.3,2.1),(0,-.2,.36),56,6.4,2.7,(.79,.87,1),(1,0,0))
    area('04 • front contour',(-4.3,1.80,2.6),(-1.18,0,.43),49,5.0,2.8,(.90,.96,1),(0,1,0))
    area('05 • back rim',(3.5,.73,2.9),(1.39,0,.5),39,4.45,2.2,(.95,.96,1),(0,1,0))
    area('06 • low blue return',(-3.4,-1.60,.36),(-1.43,0,.26),26,2.65,.35,(.10,.17,1),(0,1,0))
    area('07 • undercut wrap',(.62,3.52,.88),(.25,0,.34),17,4.1,.87,(.48,.66,.99),(1,0,0))
    velvet=bpy.data.materials.new('Studio • black velvet');velvet.use_nodes=True
    velvet.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value=(.006,.007,.011,1)
    for sign in (-1,1):
        mesh=bpy.data.meshes.new('Negative-fill strip');mesh.from_pydata([(x,sign*3.77,z) for x,z in
                 [(-5.8,.10),(5.8,.10),(5.8,.87),(-5.8,.87)]],[],[(0,1,2,3)])
        card=bpy.data.objects.new('Studio • long dark reflection card',mesh);scene.collection.objects.link(card)
        mesh.materials.append(velvet);card.visible_camera=False;card.visible_diffuse=False;card.visible_shadow=False;card.visible_transmission=False
    cd=bpy.data.cameras.new('Registered full-frame camera');cam=bpy.data.objects.new('Model camera',cd)
    scene.collection.objects.link(cam);scene.camera=cam;cd.clip_start=.03;cd.clip_end=180
    scene.view_settings.view_transform='AgX'
    return scene

def configure_camera(key,ratio=16/9):
    key={'plan':'top','elevation':'profile'}.get(key,key);p=CAMERAS['views'][key]
    cam=bpy.context.scene.camera
    eye=Vector(p['eye']);target=Vector(p['target']);back=(eye-target).normalized()
    right=Vector(p['up']).cross(back).normalized();up=back.cross(right)
    cam.matrix_world=Matrix((right,up,back)).transposed().to_4x4();cam.location=eye
    f,cx,cy=p['lens'];w,h=CAMERAS['frame'];c=cam.data;c.type='PERSP';c.sensor_fit='HORIZONTAL';c.sensor_width=36.
    c.lens=36*f/w;c.shift_x=(w/2-cx)/w;c.shift_y=(cy-h/2)/w
    return cam

def render(key,filename,w,h,samples):
    configure_camera(key,w/h);s=bpy.context.scene
    s.render.resolution_x=w;s.render.resolution_y=h;s.render.resolution_percentage=100;s.cycles.samples=samples
    s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGB';s.render.filepath=str(filename)
    bpy.ops.render.render(write_still=True)
