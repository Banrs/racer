"""Generate high-resolution side-by-side, 1px silhouette overlay, and native-crop comparison sheets."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
Image.MAX_IMAGE_PIXELS = None

ROOT = Path(__file__).resolve().parent.parent
REFS = ROOT / "references"
CAMERAS = json.loads((ROOT / "model" / "cameras.json").read_text())["views"]


def load_ref(view, size=None):
    plate = CAMERAS[view]["plate"]
    im = Image.open(REFS / f"studio-{plate:03d}.jpg").convert("RGB")
    if size:
        im = im.resize(size, Image.Resampling.LANCZOS)
    return im


def contour_overlay(ref_rgb, rgba_mask, color=(0, 240, 255)):
    """Overlay a razor-thin 1px silhouette contour from rgba_mask onto ref_rgb."""
    arr = np.asarray(ref_rgb, dtype=np.uint8).copy()
    a = np.asarray(rgba_mask.split()[-1], dtype=np.uint8) > 128
    # 1px outer morphological gradient
    pad = np.pad(a, 1, mode="constant", constant_values=False)
    eroded = pad[1:-1, 1:-1] & pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    edge = a & (~eroded)
    arr[edge] = color
    return Image.fromarray(arr)


def make_stack(top_im, bot_im, labels=("Real RB17 (Top Gear)", "Model render")):
    w = max(top_im.width, bot_im.width)
    h = top_im.height + bot_im.height + 6
    out = Image.new("RGB", (w, h), (16, 20, 26))
    out.paste(top_im, (0, 0))
    out.paste(bot_im, (0, top_im.height + 6))
    draw = ImageDraw.Draw(out)
    draw.rectangle([8, 8, 360, 34], fill=(10, 14, 20))
    draw.text((14, 14), labels[0], fill=(240, 245, 255))
    draw.rectangle([8, top_im.height + 14, 360, top_im.height + 40], fill=(10, 14, 20))
    draw.text((14, top_im.height + 20), labels[1], fill=(120, 235, 255))
    return out


def make_zoom_pair(ref_full, ren_im, norm_box, out_w=1600):
    """Crop real full-res photo and model render to norm_box (x0,y0,x1,y1) and stack."""
    rw, rh = ref_full.size
    mw, mh = ren_im.size
    x0, y0, x1, y1 = norm_box
    rc = ref_full.crop((round(x0 * rw), round(y0 * rh), round(x1 * rw), round(y1 * rh)))
    mc = ren_im.crop((round(x0 * mw), round(y0 * mh), round(x1 * mw), round(y1 * mh)))
    aspect = rc.height / max(1, rc.width)
    th = max(64, round(out_w * aspect))
    rc = rc.resize((out_w, th), Image.Resampling.LANCZOS)
    mc = mc.resize((out_w, th), Image.Resampling.LANCZOS)
    return make_stack(rc, mc)


def run(render_dir, out_dir, views):
    out_dir.mkdir(parents=True, exist_ok=True)
    for view in views:
        ren_path = render_dir / f"{view}.png"
        zeb_path = render_dir / f"{view}_zebra.png"
        if not ren_path.exists():
            continue
        ren = Image.open(ren_path).convert("RGB")
        ref = load_ref(view, ren.size)
        stack = make_stack(ref, ren, (f"Real RB17 · {view} (plate {CAMERAS[view]['plate']:03d})", f"Model · {view}"))
        stack.save(out_dir / f"cmp_{view}.jpg", quality=93)
        if zeb_path.exists():
            zeb = Image.open(zeb_path).convert("RGBA")
            zeb_for_ov = zeb if zeb.size == ref.size else zeb.resize(ref.size, Image.Resampling.NEAREST)
            ov = contour_overlay(ref, zeb_for_ov)
            ov.save(out_dir / f"overlay_{view}.jpg", quality=93)
            # Also save zebra on dark bg
            bg = Image.new("RGB", zeb.size, (14, 18, 24))
            bg.paste(zeb, mask=zeb.split()[-1])
            bg.save(out_dir / f"zebra_{view}.jpg", quality=93)
        print("BUILT comparisons for", view, flush=True)

    # Critical zone zooms using full-res reference photos
    zooms = {
        "zoom_profile_nose": ("profile", (0.04, 0.34, 0.44, 0.72)),
        "zoom_profile_cockpit_sidepod": ("profile", (0.28, 0.28, 0.78, 0.72)),
        "zoom_profile_rear": ("profile", (0.60, 0.28, 0.96, 0.72)),
        "zoom_hero_nose_lamp": ("hero", (0.06, 0.36, 0.56, 0.76)),
        "zoom_hero_sidepod_cockpit": ("hero", (0.38, 0.28, 0.94, 0.74)),
        "zoom_top_forebody": ("top", (0.06, 0.14, 0.50, 0.86)),
        "zoom_top_waist_rear": ("top", (0.42, 0.14, 0.94, 0.86)),
        "zoom_detail_sidepod": ("detail", (0.10, 0.08, 0.94, 0.92)),
        "zoom_front_face": ("front", (0.08, 0.26, 0.92, 0.82)),
    }
    ref_cache = {}
    for name, (view, box) in zooms.items():
        ren_path = render_dir / f"{view}.png"
        if not ren_path.exists():
            continue
        if view not in ref_cache:
            ref_cache[view] = load_ref(view)
        ren = Image.open(ren_path).convert("RGB")
        z = make_zoom_pair(ref_cache[view], ren, box, out_w=1600)
        z.save(out_dir / f"{name}.jpg", quality=94)
        print("ZOOM", name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("renders", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--views", nargs="+", default=["profile", "hero", "front", "top", "detail", "rear", "tail"])
    a = p.parse_args()
    run(a.renders, a.out, a.views)
