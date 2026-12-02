"""Build web assets for the Glyco Brain Atlas from Allen CCFv3 (2017) files.

Inputs (ccf_raw/):
  annotation_25.nrrd      Allen CCFv3 annotation volume, 25 um, axes (AP, DV, ML)
  structure_graph.json    Allen ontology (api.brain-map.org structure_graph_download/1.json)
  meshes/<id>.obj         Allen structure meshes, vertex columns (AP, DV, ML) in um
pipeline/subregions.txt   which subregions to show under each major division

Outputs (atlas_demo/data/):
  brain.glb               decimated meshes, one node per region, in scene units
  labels50.bin.gz         uint8 region index per 50 um voxel (finest listed level), C order (AP, DV, ML)
  regions.json            index -> Allen id / acronym / name / color / parent / centroid, plus transform

Region indices: 0 outside, 1 root, 2..15 major divisions, 16.. subregions (parent = division index).
Voxels in a division but in none of its listed subregions keep the division index.

Scene coordinates (right-handed, Y up, anterior toward +Z):
  x = (MLc - ML) * S,  y = (DVc - DV) * S,  z = (APc - AP) * S

Usage:
  pip install numpy trimesh fast-simplification pynrrd networkx
  bash pipeline/fetch_meshes.sh        # downloads any missing meshes
  python pipeline/build_ccf_assets.py
"""
import gzip
import json
from pathlib import Path

import nrrd
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "ccf_raw"
OUT = ROOT / "atlas_demo" / "data"

S = 1 / 4200.0                       # um -> scene units (brain ~3.1 units long)
VOX = 25.0
DOWN = 2                             # 25 um -> 50 um label volume
# Major divisions shown in the viewer (Allen ids), plus a mesh face budget for each.
DIVISIONS = [
    (315, 24000), (698, 14000), (1089, 16000), (703, 10000), (477, 14000), (803, 10000),
    (549, 12000), (1097, 12000), (313, 12000), (771, 10000), (354, 10000), (512, 20000),
    (1009, 30000), (73, 12000),
]
ROOT_ID, ROOT_FACES = 997, 50000


def flatten(node, out, path=()):
    path = path + (node["id"],)
    node["_path"] = path
    out[node["id"]] = node
    for c in node.get("children", []):
        flatten(c, out, path)
    return out


def read_subregions(structs):
    by_acr = {s["acronym"]: sid for sid, s in structs.items()}
    subs = []                                     # (sub_id, division_id)
    for line in (ROOT / "pipeline" / "subregions.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        div, names = line.split(":", 1)
        div_id = by_acr[div.strip()]
        for a in names.split():
            sid = by_acr[a]
            assert div_id in structs[sid]["_path"], f"{a} is not under {div}"
            subs.append((sid, div_id))
    return subs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    graph = json.loads((RAW / "structure_graph.json").read_text(encoding="utf-8"))
    structs = flatten(graph["msg"][0], {})
    subs = read_subregions(structs)

    ids = [ROOT_ID] + [d for d, _ in DIVISIONS] + [s for s, _ in subs]
    assert len(ids) < 256
    index_of = {sid: i + 1 for i, sid in enumerate(ids)}
    parent_of = {s: index_of[d] for s, d in subs}

    ann, hdr = nrrd.read(str(RAW / "annotation_25.nrrd"))
    ann = np.ascontiguousarray(ann)
    print("annotation", ann.shape, ann.dtype)
    labels = np.unique(ann)
    lut_vals = np.zeros(len(labels), np.uint8)
    for k, lab in enumerate(labels):
        if lab == 0:
            continue
        path = structs[int(lab)]["_path"] if int(lab) in structs else (ROOT_ID,)
        idx = 1
        for p in reversed(path):           # deepest listed ancestor wins
            if p in index_of and p != ROOT_ID:
                idx = index_of[p]
                break
        lut_vals[k] = idx
    region = lut_vals[np.searchsorted(labels, ann)]

    # division-level map: subregion index -> its division index
    to_div = np.arange(256, dtype=np.uint8)
    for s, d in subs:
        to_div[index_of[s]] = index_of[d]
    division = to_div[region]

    shape = np.array(region.shape)
    center_um = shape * VOX / 2.0          # (APc, DVc, MLc)

    def to_scene(ap, dv, ml):
        return np.stack([(center_um[2] - ml) * S, (center_um[1] - dv) * S, (center_um[0] - ap) * S], axis=-1)

    lab50 = np.ascontiguousarray(region[::DOWN, ::DOWN, ::DOWN])
    (OUT / "labels50.bin.gz").write_bytes(gzip.compress(lab50.tobytes(), 9))
    print("labels50", lab50.shape, (OUT / "labels50.bin.gz").stat().st_size, "bytes")

    # centroids + volumes from the 25 um volume
    regions = []
    for i, sid in enumerate(ids):
        idx = i + 1
        if sid == ROOT_ID:
            m = region > 0
        elif sid in parent_of:
            m = region == idx
        else:
            m = division == idx
        pts = np.argwhere(m)
        c = pts.mean(axis=0) * VOX + VOX / 2 if len(pts) else center_um
        st = structs[sid]
        regions.append({
            "index": idx, "id": sid, "acronym": st["acronym"], "name": st["name"],
            "color": "#" + st["color_hex_triplet"].lower(),
            "parent": parent_of.get(sid, 1 if sid != ROOT_ID else 0),
            "level": 0 if sid == ROOT_ID else (2 if sid in parent_of else 1),
            "centroid": [round(float(v), 4) for v in to_scene(*c)],
            "volume_mm3": round(float(m.sum()) * (VOX / 1000) ** 3, 3),
        })

    # meshes -> one GLB
    scene = trimesh.Scene()
    budget = dict(DIVISIONS)
    budget[ROOT_ID] = ROOT_FACES
    for r in regions:
        if r["level"] == 2:
            budget[r["id"]] = int(np.clip(r["volume_mm3"] * 450, 1200, 6000))
    for sid in ids:
        mesh = trimesh.load(RAW / "meshes" / f"{sid}.obj", force="mesh", process=True)
        n0 = len(mesh.faces)
        target = budget[sid]
        if n0 > target:
            mesh = mesh.simplify_quadric_decimation(face_count=target)
        v = mesh.vertices
        mesh.vertices = to_scene(v[:, 0], v[:, 1], v[:, 2])
        mesh.fix_normals()
        mesh.visual = trimesh.visual.ColorVisuals(mesh)
        name = f"r{index_of[sid]}"          # acronyms are not safe glTF node names (spaces, dashes)
        scene.add_geometry(mesh, node_name=name, geom_name=name)
        print(f"{structs[sid]['acronym']:12s} faces {n0:7d} -> {len(mesh.faces):6d}")
    scene.export(OUT / "brain.glb")
    print("brain.glb", (OUT / "brain.glb").stat().st_size, "bytes")

    meta = {
        "source": "Allen Mouse Brain Common Coordinate Framework v3 (2017), Allen Institute for Brain Science",
        "scale_per_um": S, "center_um_ap_dv_ml": center_um.tolist(),
        "labels50": {"shape_ap_dv_ml": list(lab50.shape), "voxel_um": VOX * DOWN},
        "bounds": {k: round(float(v), 4) for k, v in zip(("x", "y", "z"), (center_um[2] * S, center_um[1] * S, center_um[0] * S))},
        "regions": regions,
    }
    (OUT / "regions.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("regions.json written,", len(regions), "regions")


if __name__ == "__main__":
    main()
