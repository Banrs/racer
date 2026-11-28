# Red Bull RB17 R57

Standalone final-design model for Racer. [Game GLB](model/rb17-r57.glb) · [Editable assembly](model/rb17-r57.blend) · [Per-part triangle counts](model/model-info.json)

| Model data | Value |
| --- | --- |
| Assembled triangles | 765,822 |
| Triangles in mesh definitions | 708,782 |
| Mesh instances | 199 |
| Maximum subdivision | Catmull–Clark level 2 |
| Requested assembled range and ceiling | 750,000–900,000 and 1,000,000 |
| Authoring coordinate system | Metres, X aft, Y right, Z up |
| Runtime coordinate system | glTF Y-up, nose along negative X |

## Body and reference dimensions

The front and rear wheel shoulders have continuous transverse sections tangent to their circular rolled openings. Each long crown slot is trimmed into its shoulder at the position derived from the overhead and side photographs. The forward sidepod shoulder shares vertices with the front fender. At the rear wheel the sidepod deck turns into the underwash wall on a common rounded section. A cubic section spans the carbon engine cover and its painted shoulder. The small openings are subtractive trims applied after subdivision. Their formed edges terminate inside the laminates. The parent control cages and the cutting profiles are editable. Each wheel crown has a long relief and five small openings beside the suspension bay. The roof scoop has a forward inlet and four openings on either side of its centre ridge. Two hooked through-openings flank the exhaust on the carbon deck. Each retains a tongue of the parent laminate. The studio side exposure shows six swept sidepod louvres per side and a separate upper slot. Four sidepod louvres are fully visible in the overhead exposure. [Front and rear openings, overhead original](https://www.topgear.com/sites/default/files/2025/12/005_0.jpg) · [Side original](https://www.topgear.com/sites/default/files/2025/12/004_0.jpg) · [Rear oblique original](https://www.topgear.com/sites/default/files/2025/12/008_0.jpg)

The inboard clamshell shutline rises towards the rear wheel. The outboard rollover has a shallower longitudinal pitch of 26 mm per 390 mm. One quad sheet spans the painted band between them and continues around the rollover into the extractor. The shutline has a backed return, and the wheel-crown relief opens farther aft. The inner aperture and the lower blade have their own physical profiles. The four-sided outlet passes through the sloping wall, with circular corner fillets. The formed carbon liner follows the inner normal of the outer mould. [Front three-quarter original](https://www.topgear.com/sites/default/files/2025/12/003_0.jpg) · [Side original](https://www.topgear.com/sites/default/files/2025/12/004_0.jpg) · [Sidepod geometry](sidepod-seats.json) · [Rear clamshell geometry](rear-press.json)

The model wheelbase is 3,185 mm. The parked blue car photograph yields 3,032–3,314 mm with nominal tyre diameters of 710 mm front and 730 mm rear. The wheel-opening radii in the model are 380 mm front and 390 mm rear. The local section radii, laminate thicknesses and concealed duct depths are photographic reconstructions. [Scale measurements](photo-scale.json) · [Clamshell sections](clamshell-die.json) · [Upper openings](upper-openings.json)

## Measured photo fit

With the registered cameras and nominal 3,185 mm wheelbase, the four inner sidepod outlet corners have maximum contour-normal offsets of 8.5 mm in the front three-quarter view and 5.5 mm in the side view. The front shelf reaches 11.9 mm in the head-on view and the unobstructed far rear haunch reaches 12.1 mm in the rear quarter. The largest measured aft shoulder offset is 25.3 mm where the wing overlaps the body in projection. Independent hardware landmarks and tyre-based scaling limit claims about absolute dimensions. [Per-feature measurements and native fore-seam readings](photo-fit.json)

## Photographs

The index covers 60 publisher images. The manifest contains source pages, direct image URLs, native dimensions and SHA-256 hashes. The registered silver overhead is 15,000 pixels wide. Native PNG comparisons use one render pixel per original photograph pixel. [Original photo index](REFERENCES.md) · [Publisher manifest](reference-sources.json) · [Camera and crop coordinates](photo-cameras.json) · [Comparison sheets](preview/native)

## Build interface

The GLB contains the runtime geometry, materials and 13 images. Its use in a game requires a glTF 2.0 loader. The authoring environment is CPython 3.13 with bpy 5.3.0. The generator contains 4,581 physical lines across 17 Python modules, including comments and blank lines. Two separate scripts handle photographs. The procedural build takes its input from the local source files and the [editable cage library](package). [Dependency versions](requirements.txt)

A clean checkout uses CPython 3.13 with `venv` and `ensurepip` available. The build commands run from the repository root.

```sh
cd assets/rb17/solo
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python build_car.py build/rb17.blend --glb build/rb17.glb --counts build/model-info.json
```

| Entry point | Output |
| --- | --- |
| `build_car.py build/rb17.blend --glb build/rb17.glb --counts build/model-info.json` | Editable assembly, game model and installed counts |
| `fetch_originals.py ./photo-library` | Original publisher files |
| `photograph.py model/rb17-r57.blend build/review front-fender-sidepod-plan --originals ./photo-library` | Native reference and render comparison |

