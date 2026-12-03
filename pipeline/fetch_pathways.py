"""Fetch real projection paths and target strengths from the Allen Mouse Brain Connectivity Atlas
(Oh et al., Nature 2014; api.brain-map.org, documented services), one request at a time, cached on disk.

  target_spatial search  -> experiments projecting to a seed voxel, with the traced path seed -> injection site (CCF um)
  ProjectionStructureUnionize -> projection density / normalized volume per target structure

Cre-line experiments are used only where `cre` is given, so that the traced cells match the pathway's name.
Output: ccf_raw/conn/paths.json  (build_pathways.py turns it into atlas_demo/data/pathways.json)
"""
import hashlib, json, os, sys, time, urllib.parse, urllib.request
import numpy as np, nrrd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CACHE = os.path.join(ROOT, "ccf_raw", "conn"); os.makedirs(CACHE, exist_ok=True)
API = "http://api.brain-map.org/api/v2/data/query.json?criteria="

# key, sources, targets (site acronyms), optional Cre lines, contralateral targets
PATHWAYS = [
    dict(key="corticospinal", src=["MO"], tgt=["CP", "VENT", "ZI", "SCm", "P-mot", "MY-mot"]),
    dict(key="somatosensory", src=["VENT"], tgt=["SS", "RT"]),
    dict(key="visual", src=["VIS"], tgt=["GENd", "LAT", "SCs", "CP", "ACA"]),
    dict(key="auditory", src=["IC", "GENd"], tgt=["GENd", "AUD", "SCm"], pairs=[("IC", "GENd"), ("IC", "SCm"), ("GENd", "AUD")]),
    dict(key="olfactory", src=["MOB"], tgt=["AON", "PIR", "COA", "ENT", "OT"], seeds=20),
    dict(key="perforant", src=["ENT"], tgt=["DG", "CA1", "CA3", "SUB"]),
    dict(key="fornix", src=["CA1", "SUB"], tgt=["LSX", "MBO", "ACB", "RSP", "ENT"]),
    dict(key="mesolimbic", src=["VTA"], tgt=["CP", "ACB", "OT", "LSX", "PL"], cre=["Slc6a3", "Th-"], seeds=16),
    dict(key="striatonigral", src=["CP"], tgt=["GPe", "GPi", "SNr"]),
    dict(key="amygdala", src=["BLA"], tgt=["ACB", "CP", "PL", "ILA", "CEA", "BST"]),
    dict(key="cerebellar", src=["CBN"], tgt=["RN", "VENT", "SCm", "ZI"], contra=True, seeds=20),
    dict(key="callosal", src=["SS"], tgt=["SS"], contra=True),
]
NSEED = 8

def get(q, tries=4):
    url = API + urllib.parse.quote(q, safe=":$,")
    f = os.path.join(CACHE, hashlib.sha1(url.encode()).hexdigest()[:16] + ".json")
    if os.path.exists(f): return json.load(open(f, encoding="utf8"))
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=90) as r: d = json.load(r)
            if not d["success"]: raise RuntimeError(str(d["msg"])[:200])
            json.dump(d["msg"], open(f, "w", encoding="utf8")); return d["msg"]
        except Exception as e:
            err = e; time.sleep(2 * (k + 1))
    print("  FAILED", err, url[:160], flush=True); return None

def main():
    by, kids = {}, {}
    def walk(n):
        by[n["acronym"]] = n["id"]; kids[n["id"]] = [n["id"]]
        for c in n.get("children", []): walk(c); kids[n["id"]] += kids[c["id"]]
    walk(json.load(open(os.path.join(ROOT, "ccf_raw", "structure_graph.json"), encoding="utf8"))["msg"][0])
    ann, _ = nrrd.read(os.path.join(ROOT, "ccf_raw", "annotation_25.nrrd")); mid = ann.shape[2] // 2
    ann = ann[::4, ::4, ::4]; mid //= 4                      # 100 um grid, like the projection grid
    vox = {}
    def seeds(acr, contra, n):
        if acr not in vox: vox[acr] = np.argwhere(np.isin(ann, kids[by[acr]]))
        v = vox[acr]; v = v[v[:, 2] < mid] if contra else v[v[:, 2] >= mid]
        rng = np.random.default_rng(by[acr]); return v[rng.permutation(len(v))[:n]] * 100 + 50
    out = []
    for P in PATHWAYS:
        pairs = P.get("pairs") or [(s, t) for s in P["src"] for t in P["tgt"]]
        res = dict(key=P["key"], paths=[])
        for s, t in pairs:
            n0 = len(res["paths"])
            for p in seeds(t, P.get("contra"), P.get("seeds", NSEED)):
                q = (f"service::mouse_connectivity_target_spatial[seed_point$eq{','.join(map(str, p))}]"
                     f"[injection_structures$eq{by[s]}][primary_structure_only$eqtrue]" + ("" if P.get("cre") else "[product_ids$eq5]"))
                m = get(q) or []
                if P.get("cre"): m = [e for e in m if any(c in (e["transgenic-line"] or "") for c in P["cre"])]
                for e in m:
                    if e.get("path"):
                        res["paths"].append(dict(s=s, t=t, exp=int(e["id"]), line=e["transgenic-line"], dens=e["density"], inj=e["injection-coordinates"],
                                                 sid=e["structure-id"], xyz=[c["coord"] for c in e["path"]], d=[c["density"] for c in e["path"]]))
            print(P["key"], s, "->", t, len(res["paths"]) - n0, "paths", len({x["exp"] for x in res["paths"] if (x["s"], x["t"]) == (s, t)}), "experiments", flush=True)
        # strengths: every experiment that contributes, at each target
        exps = sorted({x["exp"] for x in res["paths"]}); ids = ",".join(str(by[t]) for t in P["tgt"])
        res["unionize"] = []
        for k in range(0, len(exps), 20):
            q = ("model::ProjectionStructureUnionize,rma::criteria,[section_data_set_id$in" + ",".join(map(str, exps[k:k+20])) +
                 f"][structure_id$in{ids}][is_injection$eqfalse][hemisphere_id$in1,2],rma::options[num_rows$eqall]")
            res["unionize"] += [dict(exp=u["section_data_set_id"], st=u["structure_id"], hemi=u["hemisphere_id"], density=u["projection_density"], npv=u["normalized_projection_volume"]) for u in (get(q) or [])]
        out.append(res)
    json.dump(dict(ids=by, pathways=out), open(os.path.join(CACHE, "paths.json"), "w"))

if __name__ == "__main__": main()
