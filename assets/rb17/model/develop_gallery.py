"""Denoise Cycles multilayer EXRs with OIDN beauty/albedo/normal passes, then apply Blender AgX."""
import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image

def write_pfm(path,arr):
    h,w,_=arr.shape
    with path.open('wb') as f:
        f.write(f'PF\n{w} {h}\n-1.0\n'.encode())
        np.ascontiguousarray(arr[::-1],dtype='<f4').tofile(f)
def read_pfm(path):
    with path.open('rb') as f:
        assert f.readline().strip()==b'PF'
        w,h=map(int,f.readline().split()); endian=float(f.readline())
        return np.fromfile(f,dtype='<f4' if endian<0 else '>f4').reshape(h,w,3)[::-1].copy()
def develop(source,out,oidn,native_detail=False):
    import OpenEXR
    out.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory() as scratch:
        temp=Path(scratch);img=OpenEXR.File(str(source),separate_channels=True)
        channels=img.channels()
        for name,field,axes in [('color','Combined','RGB'),('albedo','Denoising Albedo','RGB'),('normal','Denoising Normal','XYZ')]:
            value=np.stack([channels[f'ViewLayer.{field}.{c}'].pixels for c in axes],axis=2)
            write_pfm(temp/(name+'.pfm'),value)
        del channels,img,value
        subprocess.run([str(oidn),'--hdr',str(temp/'color.pfm'),'--alb',str(temp/'albedo.pfm'),
                        '--nrm',str(temp/'normal.pfm'),'-o',str(temp/'result.pfm'),'--threads','3','-v','0'],check=True)
        rgb=read_pfm(temp/'result.pfm');clean=temp/'clean.exr';png=temp/'studio.png'
        output=OpenEXR.File({'compression':OpenEXR.ZIP_COMPRESSION},dict(RGB=rgb.astype('float16')))
        output.write(str(clean));del output,rgb
        code="""import bpy,sys
from pathlib import Path
a=sys.argv[sys.argv.index('--')+1:];scene=bpy.context.scene
scene.view_settings.view_transform='AgX';scene.render.image_settings.file_format='PNG'
scene.render.image_settings.color_mode='RGB';scene.render.image_settings.color_depth='8'
img=bpy.data.images.load(a[0]);img.save_render(a[1],scene=scene)"""
        helper=temp/'agx.py';helper.write_text(code)
        subprocess.run(['blender','-b','-t','1','--python-exit-code','1','-P',str(helper),'--',str(clean),str(png)],check=True,stdout=subprocess.DEVNULL)
        img=Image.open(png).convert('RGB')
        if native_detail:
            import json
            from film_record import digest
            record=json.loads(source.with_suffix('.crop.json').read_text())
            if record['exrSHA256']!=digest(source):
                raise ValueError('The material detail differs from its source film')
            _,_,width,height=record['nativeRegion'];pad=record['padding']
            assert img.size==(width+2*pad,height+2*pad)
            target=out/(source.stem+'.png')
            img.crop((pad,pad,pad+width,pad+height)).save(target)
            record['pngSHA256']=digest(target)
            (out/(source.stem+'.json')).write_text(json.dumps(record,indent=2)+'\n')
            return
        # Retain every rendered pixel for the studio and downloadable stills.
        img.save(out/(source.stem+'.webp'),'WEBP',quality=96,method=5)
        if source.stem=='hero':
            from shutil import copyfile
            copyfile(out/'hero.webp',out/'rb17-4k.webp')
        img.thumbnail((430,245),Image.Resampling.LANCZOS)
        img.save(out/(source.stem+'-sm.webp'),quality=90,method=6)
        from film_record import record_development
        record_development(source,out)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--oidn',type=Path,default=Path(os.environ.get('OIDN_DENOISE','oidnDenoise')))
    p.add_argument('--native-detail',action='store_true')
    args=p.parse_args();develop(args.source,args.output,args.oidn,args.native_detail)
