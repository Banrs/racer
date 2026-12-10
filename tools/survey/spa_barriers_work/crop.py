"""crop.py x y w mpp flight tag : north-up ortho crop centred on local-frame (x, y)"""
import sys, os
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from spa_sources import frame, ortho
x, y, w, mpp = map(float, sys.argv[1:5]); fl = sys.argv[5]; tag = sys.argv[6]
o = ortho(frame(), 'ortho' + fl)
img = o.render(x - w / 2, y - w / 2, x + w / 2, y + w / 2, mpp)
p = os.path.join(__import__('os').environ.get('SURVEY_DATA', 'D:/Coding/ClaudeCode/game2-survey-v3') + r'/spa/review/bar', f'crop_{tag}_{fl}.png')
Image.fromarray((np.clip(np.nan_to_num(img), 0, 1) * 255).astype(np.uint8)).save(p); print(p)
