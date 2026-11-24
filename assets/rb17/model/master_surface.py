"""Write both editable, untrimmed coachwork construction surfaces to Rhino 3DM."""
from pathlib import Path
import argparse
import json

def write_master(net_path,out):
    import rhino3dm as r
    data=json.loads(net_path.read_text())
    model=r.File3dm();model.Settings.ModelUnitSystem=r.UnitSystem.Meters
    cps=data['controlNet'];nu=len(cps);nv=len(cps[0])
    for sign,name in ((1,'Right master'),(-1,'Left master')):
        surface=r.NurbsSurface.Create(3,False,4,4,nu,nv)
        for j,value in enumerate(data['knotsU'][1:-1]):surface.KnotsU[j]=value
        for j,value in enumerate(data['knotsV'][1:-1]):surface.KnotsV[j]=value
        for i,row in enumerate(cps):
            for j,(x,y,z) in enumerate(row):
                surface.Points[i,j]=r.Point4d(x,y*sign,z,1)
        if not surface.IsValid:raise ValueError('Invalid cubic construction surface')
        a=r.ObjectAttributes();a.Name=name;model.Objects.AddSurface(surface,a)
    if not model.Write(str(out),8):raise OSError('Could not write Rhino file')
    loaded=r.File3dm.Read(str(out))
    assert len(loaded.Objects)==2 and all(obj.Geometry.IsValid for obj in loaded.Objects)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('net',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();write_master(a.net,a.output)
