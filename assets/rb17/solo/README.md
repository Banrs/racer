# Red Bull RB17 R57

Standalone final-design model for Racer. [Game GLB](model/rb17-r57.glb) · [Editable assembly](model/rb17-r57.blend) · [Per-part triangle counts](model/model-info.json)

| Model data | Value |
| --- | --- |
| Assembled triangles | 721,204 |
| Triangles in mesh definitions | 674,468 |
| Mesh instances | 199 |
| Maximum subdivision | Catmull–Clark level 2 |
| Requested assembled range and ceiling | 750,000–900,000 and 1,000,000 |
| Authoring coordinate system | Metres, X aft, Y right, Z up |
| Runtime coordinate system | glTF Y-up, nose along negative X |

## Body and reference dimensions

The front and rear wheel shoulders have continuous transverse sections tangent to their circular rolled openings. Each long crown slot is trimmed into its shoulder at the position derived from the overhead and side photographs. The forward sidepod shoulder shares vertices with the front fender. At the rear wheel the sidepod deck turns into the underwash wall on a common rounded section. A cubic section spans the carbon engine cover and its painted shoulder. The small openings are subtractive trims applied after subdivision. Their formed edges terminate inside the laminates. The parent control cages and the cutting profiles are editable. Each wheel crown has a long relief and five small openings beside the suspension bay. The roof scoop has a forward inlet and four openings on either side of its centre ridge. Two hooked through-openings flank the exhaust on the carbon deck. Each retains a tongue of the parent laminate. The studio side exposure shows six swept sidepod louvres per side and a separate upper slot. Four sidepod louvres are fully visible in the overhead exposure. [Front and rear openings, overhead original](https://www.topgear.com/sites/default/files/2025/12/005_0.jpg) · [Side original](https://www.topgear.com/sites/default/files/2025/12/004_0.jpg) · [Rear oblique original](https://www.topgear.com/sites/default/files/2025/12/008_0.jpg)

The painted shoulder and lower rollover share one quad surface. The shoulder rises toward the rear wheel. Over the final 70 mm of the marked run, the lower edge rises from about 617 to 619 mm. The separate crown relief begins farther aft. The inner aperture and the lower blade have their own physical profiles. The four-sided outlet passes through the sloping wall, with circular corner fillets. The formed carbon liner follows the inner normal of the outer mould. [Native side comparison](preview/native/sidepod-rising-rail-side.png) · [Native quarter comparison](preview/native/sidepod-rising-rail-quarter.png) · [Front three-quarter original](https://www.topgear.com/sites/default/files/2025/12/003_0.jpg) · [Side original](https://www.topgear.com/sites/default/files/2025/12/004_0.jpg) · [Sidepod geometry](sidepod-seats.json) · [Rear clamshell geometry](rear-press.json)

The fixed rear wing and both turned endplates share one cage. The adjustable centre flap has its own hinge clearance. At each side, the clamshell return and wing leave an opening crossed by a short tie. The lower transverse lamp has a red guide, a transmissive cover and a dark outer collar seated against the wing. The upper wing surfaces are exposed carbon. [Low rear original](https://www.topgear.com/sites/default/files/2025/12/006_0.jpg) · [High rear original](https://www.topgear.com/sites/default/files/2025/12/008_0.jpg) · [Direct rear original](https://www.topgear.com/sites/default/files/2025/12/009_0.jpg) · [Native near-endplate comparison](preview/native/rear-wing-near-endplate.png) · [Native far-endplate comparison](preview/native/rear-wing-far-endplate.png)

The model uses a nominal 3,185 mm wheelbase. The earlier package used 3,150 mm. The initial calibration tested 3,185 and 3,205 mm. Reanalysis of the parked blue car using the nominal 710 and 730 mm tyres gives a 3,032–3,314 mm envelope. All 24 lens and edge-reading trials admit both 3,150 and 3,185 mm. On the silver car the visible rim flange would need a mean diameter of about 504–506 mm for the shorter wheelbase or 510–512 mm for the longer one. The 18-inch designation measures the hidden bead seat. The wheel-opening radii in the model are 380 mm front and 390 mm rear. The local section radii, laminate thicknesses and concealed duct depths are photographic reconstructions. [Scale measurements](photo-scale.json) · [Clamshell sections](clamshell-die.json) · [Upper openings](upper-openings.json)

## Measured photo fit

At the nominal 3,185 mm wheelbase, the near rear-wing edges in low rear view 006 have RMS offsets of 2.3 and 1.6 mm. The far outer edge has a 6.7 mm RMS offset and an 11.9 mm maximum. The side, raised rear and direct rear views reach approximately 14 mm. Independent hardware landmarks and tyre-based scaling limit absolute dimensional certainty. Earlier photo measurements retain their original revision in the measurement record. [Per-feature measurements and native contour readings](photo-fit.json)

The rear fender carries a single shoulder into the wheel opening. The overhead half-breadths are within 3 mm at the measured stations from X 0.83 to 1.39 m. The leading corner still falls about 33 mm forward in the low rear projection, with an offset of 45 mm on the approach. Along the lower return the offset falls to 5 mm or less between native rows 3350 and 3600. The painted deck below the side windows uses a shared transverse section through the two panel joins. [Fender comparison](preview/native/rear-haunch-leading-transition.png) · [Overhead original](https://www.topgear.com/sites/default/files/2025/12/005_0.jpg) · [Low rear original](https://www.topgear.com/sites/default/files/2025/12/006_0.jpg)

The exported primary coachwork has one connected shell, six duplicate triangles and 169 edges incident to more than two faces. The open trim and panel boundaries are recorded separately. Across all 179 mesh definitions the topology check found zero loose vertices or edges, degenerate triangles, or inconsistent winding. [Export measurements](photo-fit.json)

## Photographs

The index covers 60 publisher images. The manifest contains source pages, direct image URLs, native dimensions and SHA-256 hashes. The registered silver overhead is 15,000 pixels wide. Native PNG comparisons use one render pixel per original photograph pixel. [Original photo index](REFERENCES.md) · [Publisher manifest](reference-sources.json) · [Camera and crop coordinates](photo-cameras.json) · [Comparison sheets](preview/native)

## Build interface

The GLB contains the runtime geometry, materials and 13 images. Its use in a game requires a glTF 2.0 loader. The authoring environment is CPython 3.13 with bpy 5.3.0. The generator contains 4,903 physical lines across 17 Python modules, including comments and blank lines. Two separate scripts handle photographs. The procedural build takes its input from the local source files and the [editable cage library](package). [Dependency versions](requirements.txt)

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

