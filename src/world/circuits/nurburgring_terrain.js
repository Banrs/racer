// Nurburgring (Nordschleife + 24h) ground heightfield and forest mask, local frame of nurburgring_sources.frame() (x0/y0 relative to the GP S/F line; each layout sets its own offset). GeoBasis-RLP DGM1 2025 (block median) and DOM1 2025 - DGM1 canopy >= 3 m; (c) GeoBasis-DE / LVermGeoRP 2026, dl-de/by-2-0. Built by tools/survey/nurburgring_terrain.py.
// paved: roads, paddocks and car parks beyond the barriers, from the orthophotos (tools/reconstruction/landcover.py).
const NURBURGRING_HEIGHTS = {"x0":-2802.0,"y0":-2124.0,"spacing":6,"nx":1350,"ny":1392,"offset":[0,0],"encoding":"uint16","zMin":288.24,"zStep":0.02,"asset":"nurburgring_heights.bin","forestAsset":"nurburgring_forest.bin","paved":{"asset":"nurburgring_paved.bin","x0":-2040.0,"y0":-1360.0,"spacing":2.5,"nx":2627,"ny":2727}};

export { NURBURGRING_HEIGHTS };
