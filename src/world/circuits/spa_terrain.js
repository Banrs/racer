// SPW, 2021–2022 airborne LiDAR ground model. Assets: float32 heights, byte-shuffled and deflated; forest mask, deflated.
// paved: roads, paddocks and car parks beyond the barriers, from the orthophotos (tools/reconstruction/landcover.py).
const SPA_HEIGHTS = {"x0":-1050,"y0":-2375,"spacing":5,"nx":501,"ny":676,"offset":[0,0],"encoding":"float32","asset":"spa_heights.bin","forestAsset":"spa_forest.bin","paved":{"asset":"spa_paved.bin","x0":-730.0,"y0":-1987.5,"spacing":2.5,"nx":728,"ny":1043}};

export { SPA_HEIGHTS };
