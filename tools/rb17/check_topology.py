"""Survey triangle boundaries on the assembled native mesh, including moving parts and glazing."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def inspect_mesh(points, faces, part, scale):
    # Split normals, material seams and the mirrored centreline often use
    # separate vertex indices. Join by position within each articulated part.
    keys = np.column_stack((np.rint(points / scale).astype(np.int64), part))
    _, original, welded = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    xyz = points[original]
    triangles = welded[faces]
    _, first, repeats = np.unique(np.sort(triangles, axis=1), axis=0,
                                  return_index=True, return_counts=True)
    # Report coincident faces independently; they must not close an open sheet
    # merely by having the same three edges a second time.
    unique = triangles[first]
    edges = np.concatenate((unique[:, [0, 1]], unique[:, [1, 2]], unique[:, [2, 0]]))
    edges, which, count = np.unique(np.sort(edges, axis=1), axis=0,
                                    return_inverse=True, return_counts=True)
    free = edges[count == 1]
    # A sub-micron bevel can place two distinct vertices in one grid cell.
    # Check each flagged junction against the actual exported coordinates.
    junctions = []
    if (count > 2).any():
        source = faces[first]
        segments = np.concatenate((source[:, [0, 1]], source[:, [1, 2]], source[:, [2, 0]]))
        for j in np.flatnonzero(count > 2):
            exact = Counter(tuple(sorted((tuple(points[a]), tuple(points[b]))))
                            for a, b in segments[which == j])
            junctions.append({"swh": xyz[edges[j]].mean(0).tolist(),
                              "onGrid": int(count[j]), "atExportPrecision": max(exact.values())})
    boundary_per_face = (count[which].reshape(3, -1) == 1).sum(axis=0)
    isolated = first[boundary_per_face == 3]
    duplicated = first[repeats > 1]
    def describe(indices):
        return [{"face": int(i), "swh": points[faces[i]].mean(axis=0).round(6).tolist()}
                for i in indices]
    components = []
    if len(free):
        local, ends = np.unique(free, return_inverse=True)
        a, b = ends.reshape(-1, 2).T
        graph = coo_matrix((np.ones(len(a), np.uint8), (a, b)), shape=(len(local), len(local)))
        n, labels = connected_components(graph, directed=False)
        groups = labels[a]
        edge_count = np.bincount(groups)
        length = np.linalg.norm(xyz[free[:, 1]] - xyz[free[:, 0]], axis=1)
        lengths = np.bincount(groups, weights=length)
        degrees = np.bincount(ends.ravel())
        for k in np.argsort(lengths)[::-1]:
            members = np.flatnonzero(labels == k)
            pts = xyz[local[members]]
            components.append({"edges": int(edge_count[k]), "lengthM": round(float(lengths[k]), 6),
                "closedLoop": bool((degrees[members] == 2).all()),
                "boundsSWH": [pts.min(axis=0).tolist(), pts.max(axis=0).tolist()]})
    return {"triangles": len(faces), "weldedVertices": len(xyz),
            "duplicateFaces": int((repeats - 1).sum()), "duplicateLocations": describe(duplicated),
            "boundaryEdges": len(free), "edgesWithOverTwoFaces": int((count > 2).sum()),
            "junctions": junctions,
            "isolatedTriangles": len(isolated), "isolatedLocations": describe(isolated),
            "boundaryComponents": components}


def check(dump, out):
    metadata = json.loads((dump / "mesh.json").read_text())
    raw = (dump / "mesh.bin").read_bytes()
    scale = .000001
    result = {"sha256": hashlib.sha256(raw).hexdigest(), "positionGridM": scale,
              "scope": "Per mesh and part. Open panels, optical seats, hidden seams and T-junctions can all have boundary edges.",
              "objects": {}}
    for o in metadata["objects"]:
        v = np.frombuffer(raw, "<f4", 3 * o["vertices"], o["positions"]).reshape(-1, 3)
        f = np.frombuffer(raw, "<u4", 3 * o["triangles"], o["indices"]).reshape(-1, 3)
        part = np.frombuffer(raw, "u1", o["vertices"], o["parts"])
        data = inspect_mesh(v.astype("d"), f, part, scale)
        result["objects"][o["name"]] = data
        print(o["name"], "edges", data["boundaryEdges"], "over-two", data["edgesWithOverTwoFaces"],
              "duplicates", data["duplicateFaces"], "isolated", data["isolatedTriangles"], flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dump", type=Path)
    cli.add_argument("out", type=Path)
    options = cli.parse_args()
    check(options.dump, options.out)
