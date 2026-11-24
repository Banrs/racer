"""Tileable clearcoat orange peel and submillimetre alloy-flake roughness."""
from pathlib import Path
from tempfile import TemporaryDirectory
import bpy
import numpy as np

def texture(name,array):
    h,w=array.shape[:2]
    with TemporaryDirectory() as directory:
        img=bpy.data.images.new(name,w,h,alpha=False,float_buffer=False,is_data=True)
        img.colorspace_settings.name='Non-Color'
        img.pixels.foreach_set(array.astype(np.float32).ravel())
        img.file_format='PNG';img.filepath_raw=str(Path(directory)/(name+'.png'));img.save();img.pack()
    return img

def apply(paint,objects):
    size=512;tile=.096;rng=np.random.default_rng(1726)
    x=np.fft.fftfreq(size,d=tile/size);y=np.fft.rfftfreq(size,d=tile/size)
    spatial=x[:,None]**2+y**2
    def filtered(radius):
        field=np.fft.irfft2(np.fft.rfft2(rng.normal(size=(size,size)))*np.exp(-2*np.pi**2*radius**2*spatial),s=(size,size))
        return (field-field.mean())/field.std()
    height=filtered(.00070)*.000007+filtered(.00022)*.000001
    dy=(np.roll(height,-1,0)-np.roll(height,1,0))/(2*tile/size)
    dx=(np.roll(height,-1,1)-np.roll(height,1,1))/(2*tile/size)
    normals=np.stack((-dx,-dy,np.ones_like(dx)),axis=2);normals/=np.linalg.norm(normals,axis=2,keepdims=True)
    normal=np.ones((size,size,4));normal[:,:,:3]=normals*.5+.5
    orm=np.ones_like(normal);orm[:,:,1]=np.clip(.276+.006*filtered(.00022)+.004*filtered(.00062),.245,.307);orm[:,:,2]=.77
    nt=paint.node_tree;new=nt.nodes.new;link=nt.links.new;bs=nt.nodes.get('Principled BSDF')
    uv=new('ShaderNodeUVMap');uv.uv_map='Paint grain 96 mm'
    for data,label in ((normal,'Ice silver clearcoat relief'),(orm,'Ice silver metallic roughness')):
        t=new('ShaderNodeTexImage');t.image=texture(label,data);link(uv.outputs[0],t.inputs['Vector'])
        if data is normal:
            n=new('ShaderNodeNormalMap');n.uv_map=uv.uv_map;n.inputs['Strength'].default_value=.40
            link(t.outputs['Color'],n.inputs['Color']);link(n.outputs[0],bs.inputs['Normal'])
        else:
            sep=new('ShaderNodeSeparateColor');link(t.outputs['Color'],sep.inputs[0])
            link(sep.outputs['Green'],bs.inputs['Roughness']);link(sep.outputs['Blue'],bs.inputs['Metallic'])
    for o in objects:
        if o.type!='MESH' or paint not in list(o.data.materials):continue
        mesh=o.data
        coords=np.empty(len(mesh.vertices)*3,dtype=np.float32);mesh.vertices.foreach_get('co',coords);coords=coords.reshape(-1,3)
        corners=np.empty(len(mesh.loops),dtype=np.int32);mesh.loops.foreach_get('vertex_index',corners)
        # A single continuous chart for the microscopic finish. Unlike panel
        # artwork, statistically isotropic flake has no directional landmarks.
        v=coords[corners];out=np.c_[v[:,0]+.16*v[:,2],v[:,1]+.66*v[:,2]]/tile
        layer=mesh.uv_layers.new(name=uv.uv_map);layer.data.foreach_set('uv',out.astype(np.float32).ravel())
