"""ccf_raw/conn/paths.json -> atlas_demo/data/pathways.json (CCF um, source -> target). No invented or mirrored traces."""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
D = json.load(open(os.path.join(R, "ccf_raw/conn/paths.json"))); ids = D["ids"]; ac = {v: k for k, v in ids.items()}
M = json.load(open(os.path.join(R, "atlas_demo/data/regions.json"), encoding="utf8"))
ix = {r["acronym"]: r["index"] - 1 for r in M["regions"]}
COL = dict(corticospinal="#ff8a5c", somatosensory="#5fd0c5", visual="#7aa2ff", auditory="#f2c14e", olfactory="#9be37a", perforant="#d58bff", fornix="#ff6fae",
           mesolimbic="#ffd166", nigrostriatal="#4cc9f0", striatonigral="#b8e986", amygdala="#ff6b6b", cerebellar="#80e0a7", callosal="#c0b7ff")
# Per-point densities along a path are zero except near its ends, so only the target-voxel density is used as a filter.
# MAX_GAP rejects paths that stop far from their own injection site.
MIN_SEED, MAX_GAP, PER_LINK = 0.02, 1200, 26
out = []
for P in D["pathways"]:
    P["paths"] = [p for p in P["paths"] if p["inj"][2] > 5700]                  # targets were searched relative to a right-side injection
    contra = P["key"] in ("callosal", "cerebellar"); cre = P["key"] == "mesolimbic"; links, lines, exps = [], [], set()
    for s, t in dict.fromkeys((p["s"], p["t"]) for p in P["paths"]):
        c = [p for p in P["paths"] if (p["s"], p["t"]) == (s, t) and p["dens"] >= MIN_SEED and len(p["xyz"]) > 5
             and np.linalg.norm(np.subtract(p["xyz"][-1], p["xyz"][-2])) <= MAX_GAP]
        seeds = {}
        for p in sorted(c, key=lambda p: -p["dens"]): seeds.setdefault(tuple(p["xyz"][0]), []).append(p)
        keep, used, k = [], {}, 0
        while len(keep) < PER_LINK and any(len(v) > k for v in seeds.values()):      # round-robin over seeds, at most 3 traces per experiment
            for v in seeds.values():
                if len(v) > k and used.get(v[k]["exp"], 0) < 3 and len(keep) < PER_LINK: keep.append(v[k]); used[v[k]["exp"]] = used.get(v[k]["exp"], 0) + 1
            k += 1
        if len(keep) < 3 or len({p['exp'] for p in keep}) < 2: print("  drop", P["key"], s, t, len(keep)); continue
        for p in keep:
            x = np.array(p["xyz"], float)
            if np.linalg.norm(x[-1] - x[-2]) > 400: x = x[:-1]                        # last point is the injection centroid; skip a long jump to it
            x = x[::-1]; q = np.pad(x, ((1, 1), (0, 0)), "edge"); y = (q[:-2] + 2*x + q[2:]) / 4; y[0], y[-1] = x[0], x[-1]
            lines.append(dict(s=ix[s], t=ix[t], e=p["exp"], xyz=y.round().astype(int).ravel().tolist()))
        # strength: every contributing experiment with this source, at this target, on the traced side
        E = {p["exp"]: p["inj"][2] for p in P["paths"] if p["s"] == s}
        u = [x["density"] for x in P["unionize"] if x["st"] == ids[t] and x["exp"] in E and x["hemi"] == ((2 if E[x["exp"]] > 5700 else 1) if not contra else (1 if E[x["exp"]] > 5700 else 2))]
        links.append(dict(s=ix[s], t=ix[t], density=round(float(np.mean(u)), 4) if u else 0, n=len(u))); exps |= set(E)
    if not links: print("DROPPED", P["key"]); continue
    out.append(dict(key=P["key"], color=COL[P["key"]], src=list(dict.fromkeys(l["s"] for l in links)), links=links, nExp=len(exps), cre=cre, contra=contra, lines=lines))
    print(P["key"], len(lines), "lines", len(exps), "exps", [(M["regions"][l["s"]]["acronym"], M["regions"][l["t"]]["acronym"], l["density"], l["n"]) for l in links])
f = os.path.join(R, "atlas_demo/data/pathways.json")
json.dump(dict(source="Allen Mouse Brain Connectivity Atlas (Oh et al., Nature 2014), api.brain-map.org", pathways=out), open(f, "w"), separators=(",", ":"))
n = os.path.getsize(f); print(n, "bytes")
