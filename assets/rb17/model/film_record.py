"""Keep the studio image, the camera and the mesh together through colour development."""
import hashlib
import json
from pathlib import Path


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def record_film(exr, source_sha, camera, width, height, samples, look=None):
    data = {
        'glbSHA256': source_sha, 'camera': camera, 'pixels': [width, height],
        'samples': samples, 'sourceEXRSHA256': digest(exr),
    }
    if look:
        data['lightingAndSampling'] = look
    exr.with_suffix('.film.json').write_text(json.dumps(data, indent=2) + '\n')


def record_development(exr, directory):
    film = exr.with_suffix('.film.json')
    if not film.exists():
        return
    data = json.loads(film.read_text())
    if data['sourceEXRSHA256'] != digest(exr):
        raise ValueError('The developed EXR differs from its registered camera film')
    data['sha256'] = digest(directory/(exr.stem + '.webp'))
    data['thumbnailSHA256'] = digest(directory/(exr.stem + '-sm.webp'))
    (directory/(exr.stem + '.developed.json')).write_text(json.dumps(data, indent=2) + '\n')
