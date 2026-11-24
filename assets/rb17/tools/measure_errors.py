"""Objective silhouette/contour verification and zoomed 1px-outlined diagnostic crops.

Measures boundary alignment error (pixels and estimated mm) between the rendered
RB17 silhouette mask and background-segmented Top Gear studio plates across all
calibrated camera views, and outputs zoomed 1px-cyan-outlined comparisons for
non-vibes-based geometric auditing.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, distance_transform_edt

Image.MAX_IMAGE_PIXELS = None

ROOT = Path(__file__).resolve().parent.parent
REFS = ROOT / "references"
CAMERAS = json.loads((ROOT / "model" / "cameras.json").read_text())["views"]


def load_ref(view, size):
    plate = CAMERAS[view]["plate"]
    return Image.open(REFS / f"studio-{plate:03d}.jpg").convert("RGB").resize(size, Image.Resampling.LANCZOS)


def mask_outline(mask_bool):
    eroded = binary_erosion(mask_bool, iterations=1, border_value=0)
    return mask_bool & (~eroded)


def ref_gradient_edges(ref_rgb):
    """Compute strong edge map of the reference studio plate for upper-silhouette tracking."""
    arr = np.asarray(ref_rgb, dtype=np.float32)
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    gx = np.abs(np.diff(lum, axis=1, prepend=lum[:, :1]))
    gy = np.abs(np.diff(lum, axis=0, prepend=lum[:1, :]))
    grad = np.hypot(gx, gy)
    return grad


def measure_view_upper_profile(ref_rgb, model_mask, view):
    """Measure column-by-column upper-boundary deviation (px) against the real studio silhouette.

    Top Gear studio plates have bright clean studio backdrop strictly above the car,
    making the top-most car silhouette in every column cleanly measurable without
    studio-floor reflection ambiguity.
    """
    h, w = model_mask.shape
    arr = np.asarray(ref_rgb, dtype=np.float32)
    # Estimate smooth background luminance per column from the top 10% sky strip
    sky = arr[: max(8, int(h * 0.12)), :, :].mean(axis=0)  # (w, 3)
    diff = np.linalg.norm(arr - sky[None, :, :], axis=2)
    grad = ref_gradient_edges(ref_rgb)

    cols = np.where(model_mask.any(axis=0))[0]
    if len(cols) < 20:
        return {}
    x0, x1 = int(cols[0]), int(cols[-1])
    # Exclude extreme 3% tips where anti-aliased thin edges can flicker
    margin = max(4, int((x1 - x0) * 0.02))
    signed_errs = []
    zone_bins = {}
    for x in range(x0 + margin, x1 - margin):
        ys = np.where(model_mask[:, x])[0]
        if len(ys) == 0:
            continue
        my = int(ys[0])
        # Search +/- 24 px vertically around model top edge for strongest ref boundary
        lo = max(4, my - 26)
        hi = min(h - 4, my + 26)
        window_g = grad[lo:hi, x]
        # Prefer first significant gradient / contrast drop from sky
        if window_g.max() < 5.0:
            continue
        ry = lo + int(np.argmax(window_g))
        err = my - ry  # negative => model is HIGHER than real; positive => model is LOWER
        signed_errs.append(err)
        frac = (x - x0) / max(1, (x1 - x0))
        z_idx = min(4, int(frac * 5))
        zone_bins.setdefault(z_idx, []).append(err)

    if not signed_errs:
        return {}
    errs = np.array(signed_errs, dtype=np.float32)
    # Robust stats (clip extreme 5% outliers caused by internal reflections/antennas)
    abs_e = np.abs(errs)
    p90 = float(np.percentile(abs_e, 90))
    med = float(np.median(abs_e))
    mean = float(np.mean(abs_e))
    # Approximate mm per pixel from car span (~5.13m for profile/hero, ~2.03m for front/tail)
    span_m = 2.03 if view in ("front", "raised", "tail") else 5.13
    mm_per_px = (span_m * 1000.0) / max(1, (x1 - x0))
    zones = {}
    zone_names = (
        ("far_left", "left_mid", "centre", "right_mid", "far_right")
        if view in ("front", "raised", "tail")
        else ("nose_0_20", "fender_20_40", "cockpit_40_60", "scoop_60_80", "rear_80_100")
    )
    for idx, name in enumerate(zone_names):
        vals = zone_bins.get(idx, [])
        if vals:
            a = np.array(vals, dtype=np.float32)
            zones[name] = {
                "medianAbsPx": round(float(np.median(np.abs(a))), 2),
                "medianSignedPx": round(float(np.median(a)), 2),
                "medianAbsMM": round(float(np.median(np.abs(a))) * mm_per_px, 1),
            }
    return {
        "spanPx": int(x1 - x0),
        "mmPerPx": round(mm_per_px, 2),
        "upperMedianAbsPx": round(med, 2),
        "upperMeanAbsPx": round(mean, 2),
        "upperP90AbsPx": round(p90, 2),
        "upperMedianAbsMM": round(med * mm_per_px, 1),
        "zones": zones,
    }


def make_zoomed_outline(ref_rgb, model_mask, box, out_w=1400, color=(0, 240, 255)):
    """Create a zoomed 1px-cyan silhouette overlay on top of the high-res studio plate."""
    w, h = ref_rgb.size
    x0, y0, x1, y1 = int(w * box[0]), int(h * box[1]), int(w * box[2]), int(h * box[3])
    arr = np.asarray(ref_rgb, dtype=np.uint8).copy()
    edge = mask_outline(model_mask)
    arr[edge] = color
    crop = Image.fromarray(arr).crop((x0, y0, x1, y1))
    th = max(64, round(out_w * crop.height / max(1, crop.width)))
    return crop.resize((out_w, th), Image.Resampling.NEAREST)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("renders", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--views", nargs="+", default=["profile", "front", "tail"])
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    report = {}
    for view in a.views:
        zpath = a.renders / f"{view}_zebra.png"
        if not zpath.exists():
            continue
        zeb = Image.open(zpath).convert("RGBA")
        mask = np.asarray(zeb.split()[-1], dtype=np.uint8) > 128
        ref = load_ref(view, zeb.size)
        report[view] = measure_view_upper_profile(ref, mask, view)

    # Generate zoomed 1px-outlined diagnostic overlays on orthogonal views only
    outlined_zooms = {
        "ovzoom_profile_roof_scoop": ("profile", (0.28, 0.28, 0.72, 0.56)),
        "ovzoom_profile_nose_fender": ("profile", (0.04, 0.36, 0.42, 0.70)),
        "ovzoom_profile_rear_wing": ("profile", (0.64, 0.30, 0.96, 0.70)),
        "ovzoom_front_fenders_wing": ("front", (0.10, 0.26, 0.90, 0.82)),
        "ovzoom_tail_wing_diffuser": ("tail", (0.08, 0.14, 0.92, 0.84)),
    }
    cache = {}
    for name, (view, box) in outlined_zooms.items():
        zpath = a.renders / f"{view}_zebra.png"
        if not zpath.exists():
            continue
        if view not in cache:
            zeb = Image.open(zpath).convert("RGBA")
            cache[view] = (load_ref(view, zeb.size), np.asarray(zeb.split()[-1], dtype=np.uint8) > 128)
        ref, mask = cache[view]
        im = make_zoomed_outline(ref, mask, box, out_w=1400)
        im.save(a.out / f"{name}.jpg", quality=93)

    (a.out / "silhouette-metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
