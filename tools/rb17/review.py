"""Build a local comparison page from a single RB17 mesh dump and its renders."""
import argparse
from html import escape
import json
from pathlib import Path


GROUPS = [
    ("Front", "finish", [
        ("fender_front", "Front fender crown and its inboard turn"),
        ("fore_front", "Front fender and suspension bay"),
        ("front", "Front elevation"),
        ("fore_low", "Low front three-quarter"),
        ("nose_side", "Leading edge in profile"),
        ("suspension_front", "Upper and lower edges of the front bay"),
    ]),
    ("Whole car", "finish", [
        ("front34", "Front three-quarter"), ("side", "Side elevation"),
        ("plan", "Overhead"), ("rear_q", "Rear three-quarter"),
    ]),
    ("Rear", "finish-lit", [
        ("rear_fixture", "Open space above the tow fixture"),
        ("rear_fixture_elevation", "Central hardware in rear elevation"),
        ("diffuser_rear", "Diffuser exit"), ("diffuser_low", "Low rear three-quarter"),
        ("diffuser_quarter", "Upper blades and tunnel roofs"),
    ]),
    ("Body sections", "finish", [
        ("rear_uq", "Engine cover and rear shoulders"), ("rear", "Rear elevation"),
        ("exhaust_rear_q", "Dorsal cover and exhaust"), ("ws_hf", "Windscreen and roof"),
        ("rear_bay_plan", "Rear fork in plan"), ("rear_bay_angle", "Rear fork below the shell"),
    ]),
]


def make(folder):
    objects = json.loads((folder / "finish-mesh/mesh.json").read_text())["objects"]
    exterior = sum(o["triangles"] for o in objects if o["name"] != "cockpit")
    links, sections = [], []
    for i, (title, directory, views) in enumerate(GROUPS):
        figures = []
        for view, caption in views:
            path = f"{directory}/{view}.jpg"
            if (folder / path).is_file():
                figures.append(f'<figure><figcaption>{escape(caption)}</figcaption>'
                    f'<a href="{path}"><img src="{path}" alt="{escape(caption)} comparison" '
                    f'loading="{"eager" if not (sections or figures) else "lazy"}"></a></figure>')
        if figures:
            links.append(f'<a href="#section{i}">{title}</a>')
            sections.append(f'<section id="section{i}"><h2>{title}</h2>{"".join(figures)}</section>')
    if not sections:
        raise ValueError("Render the finish or finish-lit comparisons before building the review.")
    game = ""
    if (folder / "normal-run/final-race.png").exists():
        game = ('<section><h2>In game</h2><a href="normal-run/final-race.png"><img loading="lazy" '
                'src="normal-run/final-race.png" alt="RB17 driving in Alpenglow"></a></section>')
    native = 'engine-cover-native.jpg'
    detail = f' · <a href="{native}">Engine cover at native pixel size</a>' if (folder/native).is_file() else ''
    source = "../../../../assets/rb17/solo/photo-library/references/raw/topgear_studio/tg_studio_12_013_0.jpg"
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport"
 content="width=device-width,initial-scale=1"><title>RB17 exterior review</title><style>
 :root{{color-scheme:dark}}*{{box-sizing:border-box}}body{{margin:0;background:#12161b;color:#eaf0f3;font:16px/1.5 system-ui,sans-serif}}
 header,main{{max-width:1500px;margin:auto;padding:24px clamp(14px,3vw,48px)}}header p{{max-width:80ch}}
 h1,h2,figcaption{{font-weight:600}}h1{{font-size:2.2rem;margin:0}}h2{{margin:1rem 0}}
 a{{color:#97d8fc;text-underline-offset:.18em}}nav{{display:flex;gap:1rem;flex-wrap:wrap}}section{{margin:0 0 3rem}}
 figure{{margin:0 0 1.2rem}}figcaption{{margin:.45rem 0}}img{{display:block;width:100%;height:auto}}
 small{{color:#bbc7d0}}</style><header><h1>Red Bull RB17 exterior</h1>
 <p>Silver final design. Each pair shows the original photograph on the left and the native JavaScript mesh
 on the right, through the same camera. The rear diffuser views use low raking lights.</p>
 <p><small>{exterior:,} exterior triangles including the four wheels · 3.150 m model wheelbase</small></p>
 <nav>{"".join(links)}<a href="../reference-2026/index.html">Photo library</a>
 <a href="../../../../HANDOFF.md">Modelling handoff</a></nav></header>
 <main>{"".join(sections)}{game}<section><h2>Studio original</h2>
 <a href="{source}">Rear bulkhead and engine cover, 14,998 × 8,437</a>{detail}</section></main></html>'''
    (folder / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?", default=Path(__file__).parent/"out/front-revision")
    make(cli.parse_args().folder)
