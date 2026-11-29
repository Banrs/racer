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
    # The forebody through each calibrated camera, large enough to read form and outline together
    "fore_side": {"cam": "rbat_side", "rect": [600, 2900, 5500, 4700]},
    "fore_front": {"cam": "rbat_front", "rect": [1300, 1700, 5700, 4500]},
    "fender_front": {"cam": "rbat_front", "rect": [1630, 1854, 3764, 3119]},
    "fore_high": {"cam": "tg02_high_front", "rect": [1900, 1500, 7000, 5000]},
    "fore_q34": {"cam": "tg03_front34", "rect": [700, 2500, 6700, 5300]},
    "fore_plan": {"cam": "rbat_plan", "rect": [1100, 4100, 6300, 7300], "zebraAxis": (0.0, 1.0, 0.0)},
    "fore_low": {"cam": "tg10_low_front_detail", "rect": [1500, 300, 13500, 6800]},
    "fore_rear": {"cam": "tg11_rearward_detail", "rect": [1500, 0, 9500, 4600]},
    "capedge": {"cam": "tg02_high_front", "rect": [2050, 2250, 3350, 3750]},
    "lamp_hf": {"cam": "tg02_high_front", "rect": [2300, 3250, 3500, 4450]},
    "ws_hf": {"cam": "tg02_high_front", "rect": [4300, 800, 8700, 3700]},
    "ws_plan": {"cam": "rbat_plan", "rect": [2600, 3300, 7600, 5150], "zebraAxis": (0.0, 1.0, 0.0)},
    "ws_side": {"cam": "rbat_side", "rect": [3300, 2300, 7300, 4100]},
    "lamp_front": {"cam": "rbat_front", "rect": [1750, 2550, 2950, 3550]},
    "nose_side": {"cam": "rbat_side", "rect": [920, 4200, 1470, 4710]},
    "shell_edge_front": {"cam": "rbat_front", "rect": [2110, 3010, 5540, 3870]},
    "suspension_front": {"cam": "rbat_front", "rect": [3160, 2340, 4910, 3170]},
    "fender_side": {"cam": "rbat_side", "rect": [2150, 3190, 4880, 4610]},
    "exhaust_rear_q": {"cam": "rbat_rear_q", "rect": [2700, 1300, 3860, 2340]},
    "diffuser_rear": {"cam": "rbat_rear", "rect": [2080, 2480, 8690, 4850]},
    "diffuser_low": {"cam": "rbat_rear_lq_refit", "rect": [4800, 3070, 10300, 5150]},
    "diffuser_quarter": {"cam": "rbat_rear_q", "rect": [1360, 2290, 4550, 3500]},
    "rear_fixture": {"cam": "rbat_rear_q", "rect": [2270, 2340, 3410, 3020]},
    "rear_fixture_elevation": {"cam": "rbat_rear", "rect": [4220, 2190, 6800, 3670]},
    "rear_bay_plan": {"cam": "rbat_plan", "rect": [10020, 2580, 12580, 3820]},
    "rear_bay_angle": {"cam": "rbat_rear_uq", "rect": [3780, 2760, 5280, 3920]},
    "brow_hf": {"cam": "tg02_high_front", "rect": [2500, 3500, 4300, 4700]},
    "capside": {"cam": "rbat_side", "rect": [2500, 3250, 4500, 3750]},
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
    "fore": ["fore_side", "fore_front", "fore_high", "fore_q34", "fore_plan", "fore_low", "fore_rear"],
}
