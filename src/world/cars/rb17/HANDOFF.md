# Native JavaScript RB17

The active exterior is the silver final-design RB17 built by `buildRB17Car()`. Edit the section generators in this directory and rebuild Alpenglow. The assembled exterior target is 500,000 or more triangles. The game selector uses `redbull_rb17`. [Assembly](../rb17.js) · [Car registration](../../carassets.js) · [Visual review](../../../../tools/rb17/out/front-revision/index.html)

## Reference and scale

The silver studio photographs establish the body. Read 001 head-on, 004 from the side and 005 from above to locate the same physical edge across views. Views 002 and 010 distinguish the front crown from the shoulder behind it. Original 011 shows the sidepod mouth and folded lower return. Use 009, 006 and 007 together to read the diffuser vanes and open tunnels. Original 013 fills the frame with the rear shoulder, upper fork and engine cover. The blue running car supplies secondary evidence for hidden hardware. [Reference catalogue](../../../../tools/rb17/reference-2026.json) · [Original 013](../../../../assets/rb17/solo/photo-library/references/raw/topgear_studio/tg_studio_12_013_0.jpg) · [Local photo gallery](../../../../tools/rb17/out/reference-2026/index.html)

Inspect the unmarked original before interpreting a traced line. On the front lip the upper paint surface, lower paint edge and carbon support are three different features. Beside the rear suspension opening the narrow land is silver. The trace data identifies a short obscured interval in 008. The priority for this pass is the overall form, especially the breadth of the front crown and its turn down into the bay. The smaller vent cuts can wait for clearer direct evidence.

The generator uses metres in `[s, w, h]` with s aft from the axle midpoint, w across the car and h upward. Axle stations are −1.575 and +1.575 m. The calibrated camera locations come from the earlier 3.185 m layout and are scaled by 3.150 / 3.185 for these renders. The r57 Blender files live under `assets/rb17/solo` as a historical study. The active car emits its vertices in JavaScript. [Package dimensions](package.js)

## Where the surfaces live

| Area | Current source |
| --- | --- |
| Front deck, wheel shoulders, suspension openings, painted lip and carbon keel | [Forebody](forebody.js), [nose profile](noseLip.js), [control data](fitdata.js) |
| Cockpit glass, pillars, roof intake, engine cover and exhaust trough | [Greenhouse](greenhouse.js) |
| Sidepod roof, wheel exit, waist blade, floor fence, rear arches and clamshell | [Sidepod](sidepod.js), [section controls](bodySections.js), [rear bay surface](rearBayFit.js) |
| Suspension arms, uprights and wheels | [Suspension](suspension.js), [wheels](wheels.js) |
| Curled diffuser exits, short upper blades, centre fin, tow fixture and wraparound wing | [Floor](floor.js), [rear assembly](rear.js) |

The shell sections run along and across the car. The rear floor has longitudinal depth and short upper blades with free outer tips. The lower rear light strips emit red. The upper wing edge is carbon, and the central recovery loop is pigmented red. Studio and raking-light comparisons use the same camera placements and geometry.

## State at handoff

The November 29 pass is game build `85484da70a`. Its 3.150 m native assembly has **1,332,698 exterior triangles**, including four placed wheels. The cockpit and internal structure contribute another 13,724. The canopy and headlamp covers have their own transparent draw pass. The nose tub rounds into the central keel behind the front opening.

The space between the rear body scallop and the small tow fixture is open. The broad loft that occupied it was removed from the generator. In 007, sightlines through its former position reach the suspension and the tunnel farther forward. The gearbox ends with a rounded casing near the drivetrain. Its concealed depth is inferred. The fixture and carbon surfaces read brighter in the inspection lighting than in the photograph. [Fixture in 007](../../../../tools/rb17/out/front-revision/finish-lit/rear_fixture.jpg) · [Rear elevation in 009](../../../../tools/rb17/out/front-revision/finish-lit/rear_fixture_elevation.jpg)

The front fender now carries a broad shelf into a steep inboard turn. In 001, the foreground edge has mean projected separations of 5.6 mm on the left and 6.7 mm on the right at this model scale. The silver shape visible behind it in that view is the rear haunch. The strongest remaining reflection on the outboard front cap and the transition into the rear haunch are worth rechecking in whole-car views. [Head-on comparison](../../../../tools/rb17/out/front-revision/finish/fender_front.jpg) · [Foreground-edge registration](../../../../tools/rb17/out/front-revision/astra-flank/front-fender-registration-001.jpg) · [Transverse mesh sections](../../../../tools/rb17/out/front-revision/astra-flank/front-fender-sections.png)

The marked nose and its carbon support follow the side trace within 4.5 native pixels at the sampled points. The fixed overhead camera still places the nose centre about 19 mm aft of its photograph. The side profile was retained at that conflict. The diffuser’s main outlet rim has mean projected separations of 0.8–6.8 mm across the three rear cameras. Its short upper blade has a larger residual at the outer tip in 006. [Nose profile](../../../../tools/rb17/out/front-revision/finish/nose_side.jpg) · [Rear elevation under raking light](../../../../tools/rb17/out/front-revision/finish-lit/diffuser_rear.jpg) · [Low rear view](../../../../tools/rb17/out/front-revision/finish-lit/diffuser_low.jpg)

For the next modelling pass, compare the whole front, side and rear three-quarter views before returning to individual vents. The waist still reads darker and its intake shoulder more sharply creased than on the silver car. The cabin glass also reflects more light in these studio setups. The pose checks distinguish visible paint from the concealed carbon wheelhouse liners. [Side](../../../../tools/rb17/out/front-revision/finish/side.jpg) · [Rear three-quarter](../../../../tools/rb17/out/front-revision/finish/rear_q.jpg)

## Mesh and clearance

The windscreen, both side windows, both lamp covers and the suspension mesh have closed perimeters. The front lamp housings now stay inside the rolled nose edge, and the lens clears the paint in the assembled mesh. The forebody-to-sidepod join was sampled across 250 positions on the right half. Its largest vertical departure from the line between adjacent painted surfaces was 0.63 mm. [Panel join and gearbox clearance](../../../../tools/rb17/out/front-revision/clearance/final-join.json) · [Static contacts](../../../../tools/rb17/out/front-revision/clearance/final-skin.json)

The scan of all 13 emitted meshes found zero isolated, duplicate or degenerate triangles, zero reversed faces and finite unit normals. It found 38,750 boundary edges when welded by position on a 1 µm grid within each mesh and moving part. These include panel joins, trimmed apertures, attachment ends and tyre beads. Four flagged flange edges at the rear bay resolve into distinct edges with at most two incident faces at export precision. Individual boundary loops on the opaque shells still need inspection if a new view exposes a gap. [Triangle integrity](../../../../tools/rb17/out/front-revision/clearance/final-integrity.json) · [Boundary locations](../../../../tools/rb17/out/front-revision/clearance/final-topology.json)

All four tyres clear the paint and wheelhouse liners at rest. The front tyres also clear both in all 24 sampled steering and travel poses. The wishbones and uprights clear the paint and liners in all 64 sampled poses. Both rear tyres first touch the painted inner haunch at approximately **+12.9 mm** of compression and intersect it and the liner at +20 and +40 mm. The photographed rear shoulder and the game's suspension travel were retained. Check the rear wheel package against the visible shoulder before reshaping it. [Tyre sweep](../../../../tools/rb17/out/front-revision/clearance/final-tyres.json) · [First contact](../../../../tools/rb17/out/front-revision/clearance/compression-onset.json) · [Suspension sweep](../../../../tools/rb17/out/front-revision/clearance/final-rig.json)

The repository's strict projection audit exits with 2,244 flagged carbon vertices in the rear section. It compares height with projected paint under the wing and its supports. The static triangle contact report records the intersecting component pairs. [Projection audit](../../../../tools/rb17/out/front-revision/clearance/final-audit.txt)

All 15 repository tests passed. In the packaged WebGPU race the car accelerated and braked, and both transparent meshes drew in chase and cockpit views without GPU errors. The smoke harness exits on the local server's missing `favicon.ico`. A byte comparison matched 22 of 26 live mesh channels exactly. In the other four, the differences were below 2.1 × 10⁻²⁰ m in position and 5.9 × 10⁻¹¹ in a normal component. [Packaged race](../../../../tools/rb17/out/front-revision/normal-run/final-report.json) · [Live mesh comparison](../../../../tools/rb17/out/front-revision/clearance/browser-numeric.json)

## Rebuild and compare

From the repository root in Windows PowerShell, with the existing dependencies installed, run the following. The Python renderer reads the buffers emitted by the game generator.

```powershell
node tools/build.mjs
node tools/build.mjs --check
npm test
node tools/rb17/dump.mjs --out tools/rb17/out/front-revision/finish-mesh
$rb17Python = 'assets/rb17/solo/.venv/Scripts/python.exe'
$env:TMPDIR = (Resolve-Path 'tools/rb17/out/front-revision').Path
& $rb17Python tools/rb17/render.py --dump tools/rb17/out/front-revision/finish-mesh --out tools/rb17/out/front-revision/finish --views 'fender_front,front,fore_front,fore_low,front34,side,plan,rear,rear_q,rear_uq,nose_side,suspension_front,rear_bay_plan,rear_bay_angle,ws_hf,exhaust_rear_q' --panels 'photo,softlight' --width 1400 --sheet 2800 --samples 40
& $rb17Python tools/rb17/render.py --dump tools/rb17/out/front-revision/finish-mesh --out tools/rb17/out/front-revision/finish-lit --views 'rear_fixture,rear_fixture_elevation,diffuser_rear,diffuser_low,diffuser_quarter' --panels 'photo,inspection' --width 1140 --sheet 2280 --samples 44
& $rb17Python tools/rb17/check_topology.py tools/rb17/out/front-revision/finish-mesh tools/rb17/out/front-revision/clearance/final-topology.json
& $rb17Python tools/rb17/review.py
```

Review images and diagnostic dumps live in the ignored local `tools/rb17/out` folder. The generator, photo manifest and fitting tools are in the repository. The earlier `cp1` sheets record the partial forebody.
