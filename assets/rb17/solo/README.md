# RB17 R57 solo model

This is the photo-derived, final-design Red Bull RB17 for Racer. The standalone glTF has 864,528 installed triangles across 201 mesh instances. Its materials and 13 images travel inside the GLB. The editable model uses a maximum of two Catmull–Clark levels. [Game model](model/rb17-r57.glb) · [Editable assembly](model/rb17-r57.blend) · [Per-part counts](model/model-info.json)

[Front three-quarter](preview/front-quarter.jpg) · [Side](preview/side.jpg) · [Rear three-quarter](preview/rear-quarter.jpg) · [Overhead](preview/plan.jpg) · [Native-resolution comparisons](preview/native) · [Original reference photographs](REFERENCES.md)

## Fresh VM

The game can load the GLB directly. To edit or regenerate the assembly on Linux, use CPython 3.13 and the Blender Python wheel. On a fresh VM, run

```sh
git clone --branch model/rb17-solo-r57 --single-branch https://github.com/Banrs/racer.git
cd racer/assets/rb17/solo
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python build_car.py build/rb17.blend --glb build/rb17.glb --counts build/model-info.json
```

The build reads the editable cages, physical section data and packed surface finishes in this directory. The publisher images are optional for modelling and comparison. The Python entry point also runs on a machine with these versions already installed.

## Geometry and installation

The authoring coordinates are metres, with X aft, Y toward the car's right and Z up. The exported glTF is Y-up with the nose pointing along negative X. The axle centres are 3.185 m apart in this reconstruction. Each upright pivot carries a spindle for wheel rotation. The brake disc and bell turn with the spindle. The caliper stays on the upright.

| Region | Editable construction |
| --- | --- |
| Front fender and nose | The crown and rolled wheel opening share a forming surface. Behind the wheel, the painted panel turns onto a straight sill and wraps up around the sidepod inlet. The nose uses broad transverse sections through the lamp seat and cheek. The headlamp sits in a cut through the painted sheet with a folded bearing, a clear cover and six forward-facing projectors. The clamshell and front wing endplate have separate fittings. |
| Sidepod | The upper clamshell mounts to the removable sidepod. The descending lower branch and the rear wheelhouse form two sides of the extraction passage. Each side has six swept louvres, a separate upper extractor and an internal carbon duct. The first four louvres are fully exposed from directly overhead. The rear pair is visible from the side. |
| Rear haunch and floor | The formed rear clamshell ends in a circular opening and rolled return. The double Venturi floor carries the tunnel roofs, bleed openings and turned side flanges. The diffuser winglets and centre skeg are separate parts. |
| Cockpit and wheels | The windscreen, roof hoop, two door shells and their glazing have separate surfaces. Seats, fascia, wheel, wiper and mirrors are installed. Tyres and rims use spun sections, with a ground contact region in the tyre. |

The front crown, upper sidepod seats and rising rear fender share a transverse forming surface. The rear wheel courses extend across the adjacent painted quads to the suspension opening. [Clamshell sections](clamshell-die.json) · [Shared rest cages](package/body-moulds.blend) The front and rear wheel opening radii used for tooling are 380 mm and 390 mm. These dimensions and the aero sections are reconstructions from photographs. Hidden duct interiors and construction thicknesses are modelling assumptions. Individual running photographs can also show tyre deflection and a different ride height.

The model uses a 3,185 mm wheelbase. Reading the parked blue car independently, using nominal 710 mm front and 730 mm rear tyre diameters, gives a range of 3,032 to 3,314 mm across the plausible lens fits and visible tyre edges. The actual inflated tyre diameters introduce additional uncertainty. The same scale uncertainty applies to dimensions taken from the model. [Parked-car original](https://images.evo.co.uk/evo/2026/04%20April/Red%20Bull%20RB17%20evo%2003_xfipf4.jpg) · [Front tyre marking](https://levolant.jp/wp-content/uploads/2026/07/RB17_06_LV_260728_Goodwood_FoS.jpg) · [Rear tyre marking](https://levolant.jp/wp-content/uploads/2026/07/RB17_07_LV_260728_Goodwood_FoS.jpg) · [Native readings and scale range](photo-scale.json)

## Original images and native comparison sheets

The reference index links 60 retained publisher assets by feature, including the 15,000 px overhead and lamp detail. The manifest records original dimensions, source pages and file hashes. Start with the silver studio exposures for body shape. Use the separately identified blue parked and moving images for other sight lines. [Photo index](REFERENCES.md) · [Machine-readable sources](reference-sources.json)

```sh
.venv/bin/python fetch_originals.py ./photo-library --group silver-studio
.venv/bin/python photograph.py model/rb17-r57.blend build/review front-body-edge wheel-arch-mid-rear front-inlet-jamb rear-haunch-profile sidepod-underwash sidepod-brow diffuser-outlet --originals ./photo-library --samples 32
```

Each comparison places the unscaled publisher crop on the left and the model on the right, at one pixel per source pixel. Open the PNG at 100% to see that detail. [Headlamp and front edge](preview/native/front-body-edge.png) · [Front wheel opening](preview/native/wheel-arch-mid-rear.png) · [Painted panel behind the front wheel](preview/native/front-inlet-jamb.png) · [Rear wheel and haunch](preview/native/rear-haunch-profile.png)

The overhead crops show both transitions on the same assembly. [Front fender to sidepod](preview/native/front-fender-sidepod-plan.png) · [Sidepod to rear fender](preview/native/rear-fender-sidepod-plan.png)

The remaining sheets show the flow passages. [Sidepod underwash](preview/native/sidepod-underwash.png) · [Upper edge of sidepod opening](preview/native/sidepod-brow.png) · [Diffuser outlet](preview/native/diffuser-outlet.png) · [Six louvres on the studio car at native resolution](preview/native/louvre-count.png)

Whole-car views are rendered separately at the requested display width.

```sh
.venv/bin/python photograph.py model/rb17-r57.blend build/review tg03_front34 rbat_side rbat_rear_lq rbat_plan --width 2400 --samples 32
```

The camera file gives each window's origin and dimensions in the publisher original, so a later artist can inspect any area at native resolution. The fitted pinhole cameras and independent studio illumination introduce uncertainty when comparing highlights and edges. [Camera definitions](photo-cameras.json)
