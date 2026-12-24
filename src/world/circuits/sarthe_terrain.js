// Circuit de la Sarthe ground: IGN LiDAR HD MNT (Jan 2024 survey) 1 m, 5 m block median; forest: LiDAR HD MNH >= 3 m minus BD TOPO buildings, patches >= 0.1 ha, clear of a 15 m track corridor. Local frame (origin the finish line); uint16 heights, 2 cm steps, byte-shuffled and deflated; forest 1 bit/node.
// paved: roads, paddocks and car parks beyond the barriers, from the orthophotos (tools/reconstruction/landcover.py).
const SARTHE_HEIGHTS = {"x0":-710.0,"y0":-4755.0,"spacing":5.0,"nx":827,"ny":1359,"offset":[0,0],"encoding":"uint16","zMin":40.92,"zStep":0.02,"asset":"sarthe_heights.bin","forestAsset":"sarthe_forest.bin","paved":{"asset":"sarthe_paved.bin","x0":-207.5,"y0":-4252.5,"spacing":2.5,"nx":1250,"ny":2315}};

export { SARTHE_HEIGHTS };
