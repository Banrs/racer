# Racer model state

The standalone final-design Red Bull RB17 is on the `model/rb17-solo-r57` branch. The game entry point is `Alpenglow.html`. The standalone asset and build source are in [assets/rb17/solo](assets/rb17/solo).

| R57 asset fact | Value |
| --- | --- |
| Installed triangles | 675,080 |
| Triangles in mesh definitions | 628,344 |
| Installed mesh instances | 203 |
| Maximum Catmull–Clark level | 2 |
| Model wheelbase | 3.185 m nominal. The independent photos also admit 3.150 m |
| Original publisher images indexed | 60 |

[Standalone GLB](assets/rb17/solo/model/rb17-r57.glb) · [Editable assembly](assets/rb17/solo/model/rb17-r57.blend) · [Source and dimensions](assets/rb17/solo/README.md) · [Per-part counts](assets/rb17/solo/model/model-info.json) · [Original photographs](assets/rb17/solo/REFERENCES.md)

The earlier r05 study is in [assets/rb17/model](assets/rb17/model). The WebGPU game uses `buildStandInCar()` for its placeholder and exposes `setCarModel()` for a replacement.
