"""QA views for tools/rb17/render.py.

A view is either a calibrated photo camera (assets/rb17/solo/photo-cameras.json) with an optional
native-pixel window [x0, y0, x1, y1], or a free camera placed by eye and target in the car frame
[s aft, w right, h up] with a horizontal field of view in degrees.
"""

VIEWS = {
    # Whole-photo views
    "front": {"cam": "rbat_front"},
    "high_front": {"cam": "tg02_high_front"},
    "front34": {"cam": "tg03_front34"},
    "side": {"cam": "rbat_side"},
    "plan": {"cam": "rbat_plan", "zebraAxis": (0.0, 1.0, 0.0)},
    "rear_lq": {"cam": "rbat_rear_lq_refit"},
    "rear_q": {"cam": "rbat_rear_q"},
    "rear_uq": {"cam": "rbat_rear_uq"},
    "rear": {"cam": "rbat_rear"},
    "nose_detail": {"cam": "tg10_low_front_detail"},
    "rearward_detail": {"cam": "tg11_rearward_detail"},
    # Close-ups of the areas annotated at Checkpoint 1
    "cowl": {"cam": "tg02_high_front", "rect": [5150, 2350, 7800, 3850]},
    "lamp": {"cam": "tg10_low_front_detail", "rect": [7600, 1700, 11400, 5300]},
    "corner": {"cam": "rbat_front", "rect": [1500, 2300, 3700, 5000]},
    "corner_far": {"cam": "rbat_front", "rect": [7200, 2300, 9400, 5000]},
    "gap": {"cam": "tg11_rearward_detail", "rect": [2600, 200, 7400, 3000]},
    "bay": {"cam": "tg02_high_front", "rect": [2100, 2000, 6600, 4700]},
    "crown_plan": {"cam": "rbat_plan", "rect": [1400, 4300, 6200, 7100], "zebraAxis": (0.0, 1.0, 0.0)},
    # Free cameras on spots that needed a closer look
    "gapstart": {"eye": (-2.45, 1.55, 1.05), "target": (-1.93, 0.90, 0.62), "fov": 16, "size": (1600, 1000)},
    "tail": {"eye": (-0.25, 1.75, 1.15), "target": (-0.98, 0.92, 0.60), "fov": 18, "size": (1600, 1000)},
    "front_low": {"eye": (-4.4, 1.3, 0.55), "target": (-2.1, 0.45, 0.38), "fov": 26, "size": (1920, 1080)},
}

SETS = {
    "full": ["front", "high_front", "front34", "side", "plan", "nose_detail", "rearward_detail"],
    "rearset": ["rear_lq", "rear_q", "rear_uq", "rear"],
    "cp1": ["front", "high_front", "front34", "side", "plan", "nose_detail", "rearward_detail"],
    "close": ["cowl", "lamp", "corner", "corner_far", "gap", "bay", "crown_plan"],
}
