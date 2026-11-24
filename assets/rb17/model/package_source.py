"""Package a revision's authoring sources and checked inspection records."""
import argparse
import json
from pathlib import Path
import zipfile
from film_record import digest

ROOT=Path(__file__).resolve().parent.parent

def package(release,destination):
    read=lambda name:json.loads((release/name).read_text())
    checksum=digest(release/'rb17.glb')
    report=read('model-report.json');abi=read('abi.json')
    topology=read('coachwork-topology.json')
    native=read('inspection/inspection.json')
    assert checksum==report['sha256']==abi['sourceSHA256']==native['sourceSHA256']
    raster=read('native-raster-check.json')
    assert raster['sourceGLBSHA256']==checksum and set(raster['crops'])==set(native['views'])
    assert all(c['fractionWithinEightRGBLevels']>=.96 for c in raster['crops'].values())
    colour=read('native-colour-registration.json')
    assert colour['sourceGLBSHA256']==checksum and set(colour['views'])==set(native['views'])
    bonnet=read('bonnet-clearance.json')
    assert bonnet['sourceGLBSHA256']==checksum and bonnet['clearanceSamples']>0
    assert not (bonnet['absentPaintedSkin'] or bonnet['structureAboveSkin'] or any(bonnet['intersectionsWithNoseBox'].values()))
    assert abi['verified'] and not topology['failures'] and report['zeroAreaTriangles']==0
    sidepods=read('sidepod-audit.json')
    assert sidepods['sourceGLBSHA256']==checksum and not sidepods['failures']
    assert report['triangles']<=500_000 and report['vertices']<=250_000
    if (release/'cage-report.json').is_file():
        assert read('cage-report.json')['sourceGLBSHA256']==checksum
    if (release/'gltf-validation.json').is_file():
        issues=read('gltf-validation.json')['issues']
        assert not issues['numErrors'] and not issues['numWarnings']
    if (release/'native-target.json').is_file():
        host=read('native-target.json')
        assert host['publishedSlotRoundtrip'] and host['originalCpuMeshUpload']
    camera_file=json.loads((ROOT/'model/cameras.json').read_text())
    cameras=camera_file['views']
    gallery={'glbSHA256':checksum,'cameraFileSHA256':digest(ROOT/'model/cameras.json'),'cameras':{}}
    regions={'sourceGLBSHA256':checksum,'regions':{}}
    photo=read('native-photo-review.json')
    assert photo['sourceGLBSHA256']==checksum and photo['cameraFileSHA256']==digest(ROOT/'model/cameras.json')
    for key in camera_file['reviewViews']:
        film=read('cameras/'+key+'.developed.json')
        assert film['glbSHA256']==checksum and film['camera']==cameras[key]
        assert film['pixels']==[3840,2160] and film['samples']==36
        assert native['views'][key]['pixels']==cameras[key]['originalPixels']
        assert native['views'][key]['camera']=={k:cameras[key][k] for k in ('eye','target','up','lens')}
        assert digest(release/'cameras'/(key+'.webp'))==film['sha256']
        assert digest(release/'cameras'/(key+'-sm.webp'))==film['thumbnailSHA256']
        assert digest(release/'inspection'/(key+'.jpg'))==native['views'][key]['sha256']
        detail=read('material-details/'+key+'.json')
        assert detail['sourceGLBSHA256']==checksum and detail['camera']==cameras[key]
        assert detail['nativeRegion'][2:]==[1024,640] and detail['samples']==64
        assert digest(release/'material-details'/(key+'.png'))==detail['pngSHA256']
        left,top,width,height=detail['nativeRegion']
        frame_width,frame_height=cameras[key]['originalPixels']
        assert 0<=left<=frame_width-width and 0<=top<=frame_height-height
        regions['regions'][key]=detail['nativeRegion']
        gallery['cameras'][key]=film
    looks={film['lightingAndSampling'] for film in gallery['cameras'].values()}
    assert len(looks)==1
    gallery['lightingAndSampling']=looks.pop()
    (release/'render-manifest.json').write_text(json.dumps(gallery,indent=2)+'\n')
    regions_path=release/'material-details/regions.json'
    regions_path.write_text(json.dumps(regions,indent=2)+'\n')
    files={p.relative_to(ROOT).as_posix():p for pattern in ('*.py','*.mjs','*.json','README.md') for p in (ROOT/'model').glob(pattern)}
    for name in ('AGENTS.md','README.md','web/export-cage.py','web/orbit.js','web/reference-crops.py',
                 'web/check-native-display.py','package.json','package-lock.json'):
        files[name]=ROOT/name
    for name in ('rb17-master.3dm','rb17-master-net.json'):
        files['construction/'+name]=release/name
    for key in native['views']:
        name='material-details/'+key+'.json'
        files['verification/'+name]=release/name
    files['verification/material-details/regions.json']=regions_path
    for name in ('model-report.json','coachwork-topology.json','wheel-clearance.json','abi.json',
                 'bonnet-clearance.json','geometry-revision.json','rear-pose-survey.json','bonnet-photo-review.json',
                 'native-target.json','gltf-validation.json','cage-report.json','master-report.json',
                 'viewer-report.json','projection-report.json','native-photo-review.json','camera-review.json',
                 'registered-photo-review.json','hero-optical-calibration.json','hero-optical-holdouts.json',
                 'profile-optical-calibration.json','verified-rim-photometry.json','daylight-rim-holdouts.json',
                 'photograph-availability.json','native-raster-check.json','native-colour-registration.json','render-manifest.json',
                 'sidepod-audit.json','plan-width-review.json','editable-master-check.json',
                 'forebody-continuity.json','inspection/inspection.json'):
        path=release/name
        if path.is_file():files['verification/'+name]=path
    film_check=release/'studio-film-verification.json'
    if film_check.is_file():files['verification/'+film_check.name]=film_check
    destination.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=8) as archive:
        for name,path in sorted(files.items()):archive.write(path,name)
    with zipfile.ZipFile(destination) as archive:
        assert archive.testzip() is None
        for name,path in files.items():assert archive.read(name)==path.read_bytes()
    print(f'Packaged {len(files)} checked source and review files for {checksum}.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('revision',type=Path);parser.add_argument('archive',type=Path)
    a=parser.parse_args();package(a.revision,a.archive)
