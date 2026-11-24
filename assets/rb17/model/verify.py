"""Measure the complete, instanced GLB, including normal, material and UV seams."""
import argparse,json
from pathlib import Path
import numpy as np
from pack_alpenglow import Glb,scene_parts,wheel_geometry,measure_bead_seats,build

def verify(src,out):
    model=Glb(src);pieces,_=scene_parts(model)
    degenerate=[]
    for part in pieces:
        triangles=part.positions[part.indices.reshape(-1,3)].astype(np.float64)
        twice_area=np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]),axis=1)
        if np.any(twice_area<=1e-15):degenerate.append((part.name,int(np.count_nonzero(twice_area<=1e-15))))
    if degenerate:raise ValueError(f'Zero-area triangles in {degenerate}')
    meta,_,_=build(model)
    stats=meta['source'];counts=meta['counts']['assembled']
    from package import NOSE,TAIL,HALF_WIDTH
    dimensions=meta['dims']
    if abs(dimensions['length']-(TAIL-NOSE))>.060 or dimensions['width']>2*HALF_WIDTH+.11:
        raise ValueError(f'Assembled geometry contradicts the physical envelope: {dimensions}')
    accessors=model.doc['accessors'];meshes=model.doc['meshes']
    vertices=sum(accessors[p['attributes']['POSITION']]['count'] for n in model.doc['nodes'] if 'mesh' in n for p in meshes[n['mesh']]['primitives'])
    triangles=sum(accessors[p['indices']]['count']//3 for n in model.doc['nodes'] if 'mesh' in n for p in meshes[n['mesh']]['primitives'])
    if triangles>=500000 or vertices>=250000:raise ValueError(f'GLB exceeds budget: {triangles} triangles, {vertices} vertices')
    result={'sha256':model.sha,'triangles':triangles,'vertices':vertices,
            'wheelbaseMetres':meta['dims']['wheelbase'],'nominalBeadSeatMM':round(stats['nominalRimBeadDiameter']*1000,2),
            'modelDimensionsMetres':{k:meta['dims'][k] for k in ('length','width','height')},
            'instancedMeshNodes':sum('mesh' in n for n in model.doc['nodes']),
            'materials':len(model.doc['materials']),'packedTextures':len(model.doc['images']),
            'nativeTriangles':counts['triangles'],'nativeVertices':counts['vertices'],'zeroAreaTriangles':0}
    out.write_text(json.dumps(result,indent=2)+'\n');return result
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('glb',type=Path);p.add_argument('report',type=Path)
    a=p.parse_args();print(json.dumps(verify(a.glb,a.report),indent=2))
