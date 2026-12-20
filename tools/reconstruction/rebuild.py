"""Run the road and pit reconstruction from the local survey inputs, in dependency order."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from sources import RAW, SURVEY

ROOT = Path(__file__).resolve().parent
COURSES = ('spa', 'sarthe', 'nordschleife', 'nurburgring24h')
STEPS = ('points', 'returns', 'stripes', 'alignment', 'ribbon', 'stations', 'observations',
         'pavement', 'relief_map', 'verge', 'barrier_fit', 'kerbs', 'pitlanes', 'pitheight',
         'walls', 'mesh', 'surface_check', 'materials', 'pack')


def run(step, *args):
    print('+', step, *args, flush=True)
    # Release large point and raster caches between passes.
    subprocess.run([sys.executable, ROOT / (step + '.py'), *args], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT.parents[1] / 'src' / 'assets')
    parser.add_argument('--start', choices=STEPS, default=STEPS[0], help='resume a pass using its prerequisites')
    args = parser.parse_args()
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
    SURVEY.mkdir(parents=True, exist_ok=True)
    for step in STEPS[STEPS.index(args.start):]:
        if step == 'points':
            if not (RAW / 'lidar_fr.json').is_file():
                raise FileNotFoundError('Missing LiDAR index. Acquire the public surveys first (see README).')
            run(step, 'de', 'fr')
        elif step == 'returns':
            run(step, *COURSES[1:])
        elif step == 'stripes':
            for name in COURSES:
                run(step, name)
        elif step == 'relief_map':
            run(step, 'be', 'fr', 'de')
        elif step == 'pack':
            run(step, '--out', args.out, *COURSES)
        else:
            run(step, *COURSES)


if __name__ == '__main__':
    main()
