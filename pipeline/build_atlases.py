"""Public molecular atlases on the CCF, for the Lipids and Genes layers.

Lipids  Fusar Bassini et al., "The lipidomic architecture of the mouse brain", Nature 2026 (Lipid Brain Atlas).
        doi 10.5281/zenodo.15379565, maindata_2.parquet (9 GB; only the needed columns are read, by HTTP range).
        ONLY columns stored as float64 are used. The float32 lipid columns are XGBoost predictions for every pixel
        (the authors' 007-FeatureRestoration notebook), so they are not measurements and are left out.
        Naive adult mice only; GBA1 and pregnant animals are excluded. A section where a lipid dropped out is excluded
        for that lipid. 
        Pooled volume: voxels without a pixel stay empty, nothing is interpolated between sections.
        Single-brain volumes (the two densely sectioned males): along AP, gaps of at most 1000 um between neighbouring
        sections of that brain are filled linearly and MARKED as estimates. Region means never use estimates.
        Section images: each real section on its own (tilted) plane at 25 um; only pinholes from the warp are closed.
Genes   Allen Mouse Brain Atlas in situ hybridization, P56 male (Lein et al., Nature 2007), coronal experiments,
        200 um expression-energy grids from api.brain-map.org.

Output  atlas_demo/data/atlases/<layer>_<k>.bin.gz   uint8 volume (AP, DV, ML), 0 = no data, 1..255 = lo..hi
        atlas_demo/data/atlases/atlases.json         channels, scale, source, and full-precision region means
Cache   ~/.cache/glyco_brain (about 600 MB, kept out of Dropbox)
Usage   pip install numpy pandas pyarrow fsspec aiohttp requests ; python pipeline/build_atlases.py
"""
import gzip, io, json, urllib.request, zipfile
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "atlas_demo" / "data"; OUT = DATA / "atlases"; OUT.mkdir(exist_ok=True)
CACHE = Path.home() / ".cache" / "glyco_brain"
for d in ("ish", "lipid"): (CACHE / d).mkdir(parents=True, exist_ok=True)
URL = "https://zenodo.org/api/records/15379565/files/maindata_2.parquet/content"

# name, class key (cls.<key> in i18n.js), colour, on by default
LIPIDS = [("HexCer 42:2;O2", "hexcer", "#ff52db", 1), ("HexCer 42:1;O2", "hexcer", "#ff7a9c", 0), ("HexCer 40:1;O2", "hexcer", "#c77dff", 0),
          ("HexCer 40:2;O2", "hexcer", "#9d8cff", 0), ("HexCer 41:1;O2", "hexcer", "#e0a3ff", 0), ("Cer 42:2;O2", "cer", "#ffb327", 0),
          ("Cer 40:2;O2", "cer", "#ffd166", 0), ("SM 36:1;O2", "sm", "#33d6ff", 1), ("SM 34:1;O2", "sm", "#4ea8ff", 0), ("SM 38:1;O2", "sm", "#7be0ad", 0),
          ("PC 38:6", "pc", "#40e08c", 0), ("PC 40:6", "pc", "#a7e05a", 0), ("PC 34:2", "pc", "#e6e65a", 0), ("PE 40:6", "pe", "#ff8c4d", 1),
          ("PE 38:6", "pe", "#ff614d", 0), ("PS 36:1", "ps", "#59d9c9", 0), ("PI 36:4", "pi", "#b8c4ff", 0), ("LPE 22:6", "lpe", "#d9b878", 0)]
# gene, Allen experiment, colour, on by default
GENES = [("St6gal1", 74658241, "#ff52db", 1), ("St3gal3", 2567, "#ff7a9c", 0), ("St8sia1", 73907494, "#c77dff", 0), ("St8sia3", 73929595, "#9d8cff", 0),
         ("St8sia5", 72081445, "#e0a3ff", 0), ("Slc35a1", 2605, "#ffa6c9", 0), ("Fut8", 72007749, "#33d6ff", 1), ("Man1a", 69120618, "#ff614d", 1),
         ("Mgat2", 74988614, "#ff8c4d", 0), ("Mgat5", 73931638, "#ffb327", 0), ("B4galt1", 71063735, "#ffd166", 0), ("B4galt6", 2055, "#e6e65a", 0),
         ("B3gat1", 73818755, "#a7e05a", 0), ("Chst10", 74657931, "#40e08c", 0), ("Acan", 72128777, "#7be0ad", 0), ("Bcan", 154, "#59d9c9", 0),
         ("Hapln1", 77332706, "#4ea8ff", 0), ("Ugt8a", 655116, "#b8c4ff", 0), ("Fa2h", 74882584, "#8ea2ff", 0), ("Gfap", 79591671, "#ffb35c", 0),
         ("Mbp", 112202838, "#d9b878", 0)]

META = json.load(open(DATA / "regions.json", encoding="utf8"))
R = META["regions"]; NR = len(R)
LAB = np.frombuffer(gzip.open(DATA / "labels50.bin.gz").read(), np.uint8).reshape(META["labels50"]["shape_ap_dv_ml"])
PARENT = np.array([0] + [r["parent"] for r in R]); LEVEL = np.array([0] + [r["level"] for r in R])


def roll(lab, val, w=None):
    """Sum and count per region, rolled up to the division and to the whole brain."""
    w = np.ones(len(val)) if w is None else w
    s, n = np.bincount(lab, val * w, NR + 1), np.bincount(lab, w, NR + 1)
    S, N = s.copy(), n.copy()
    for L in range(2, NR + 1):
        for up in ({PARENT[L], 1} if LEVEL[L] == 2 else {1}): S[up] += s[L]; N[up] += n[L]
    return S[1:], N[1:]


def write(layer, k, vol, lo, hi):
    u = np.zeros(vol.shape, np.uint8); ok = np.isfinite(vol)
    u[ok] = 1 + np.round(np.clip((vol[ok] - lo) / (hi - lo), 0, 1) * 254)
    f = f"{layer}_{k}.bin.gz"
    (OUT / f).write_bytes(gzip.compress(u.tobytes(), 9, mtime=0)); return f


def lipid_column(n):
    f = CACHE / "lipid" / (n.replace(" ", "_").replace(":", "-").replace(";", "_") + ".npy")
    if f.exists(): return np.load(f)
    import fsspec, pyarrow.parquet as pq
    c = pq.ParquetFile(fsspec.open(URL, block_size=2**20, cache_type="readahead").open()).read(columns=[n], use_threads=False).column(0)
    assert c.type == "double", f"{n} is imputed in the source"
    a = c.to_numpy().astype("f4"); np.save(f, a); return a


def lipids():
    m = CACHE / "lipid" / "meta.pkl"
    if not m.exists():
        import fsspec, pyarrow.parquet as pq
        pq.ParquetFile(fsspec.open(URL, block_size=2**22).open()).read(columns=["Sample", "Sex", "Condition", "SectionID", "BadSection", "xccf", "yccf", "zccf", "id"]).to_pandas().to_pickle(m)
    d = pd.read_pickle(m).reset_index(drop=True)
    xyz = d[["xccf", "yccf", "zccf"]].to_numpy()
    keep = (d.Condition == "naive").to_numpy() & (d.BadSection == 0).to_numpy() & np.isfinite(xyz).all(1)
    um = xyz[keep] * 1000
    i50 = np.floor(um / 50).astype(int); inside = ((i50 >= 0) & (i50 < LAB.shape)).all(1)
    lab = np.zeros(len(um), int); lab[inside] = LAB[tuple(i50[inside].T)]
    ok = lab > 0; um, lab = um[ok], lab[ok]; idx = np.flatnonzero(keep)[ok]
    sec, mouse = d.SectionID.to_numpy()[idx].astype(int), d.Sample.astype(str).to_numpy()[idx]
    vox, shape = np.array([200, 100, 100]), (66, 80, 114)
    flat = np.ravel_multi_index(tuple(np.floor(um / vox).astype(int).clip(0, np.array(shape) - 1).T), shape)
    print("lipid pixels", len(idx), "sections", len(set(sec)), "mice", sorted(set(mouse)))
    ch = []
    for k, (n, cls, col, on) in enumerate(LIPIDS):
        a = lipid_column(n)[idx].astype(float)
        # a section where a lipid dropped out has almost no signal even in its brightest pixels
        top = pd.Series(a).groupby(sec).quantile(.98); bad = top.index[top < .25 * top.median()].to_numpy()
        g = ~np.isin(sec, bad)
        s, c = np.bincount(flat[g], a[g], np.prod(shape)), np.bincount(flat[g], minlength=np.prod(shape))
        v = np.where(c >= 4, s / np.maximum(c, 1), np.nan).reshape(shape)      # at least 4 pixels per voxel
        lo, hi = 0.0, float(np.nanpercentile(v, 99.5))
        S, N = roll(lab[g], a[g])
        # region means are the mean of per-mouse means, so a densely sectioned brain does not dominate
        ms, mn = [], []
        for mm in sorted(set(mouse)):
            q = g & (mouse == mm)
            if q.any(): x, y = roll(lab[q], a[q]); ms.append(np.where(y >= 50, x / np.maximum(y, 1), np.nan)); mn.append(y >= 50)
        ms = np.array(ms); nm = np.sum(mn, 0)
        mean = np.where(nm > 0, np.nansum(ms, 0) / np.maximum(nm, 1), np.nan)
        ch.append(dict(name=n, cls=cls, color=col, on=on, file=write("lipid", k, v, lo, hi), lo=lo, hi=hi, n=[int(x) for x in nm], sections=int(len(top) - len(bad)),
                       mean=[None if not np.isfinite(x) else float(f"{x:.4g}") for x in mean]))
        print(f"  {n:16s} dropped sections {len(bad):2d}  voxels {np.isfinite(v).sum()}  regions {np.isfinite(mean).sum()}")
    return dict(key="lipid", shape=shape, voxel=[int(x) for x in vox], mice=len(set(mouse)), channels=ch)


BRAINS = [("SecondAtlas", "b2"), ("ReferenceAtlas", "b1")]
MAXGAP = 1000.0                                       # um; wider gaps stay empty


def fill_columns(AP, V, centers):
    """Linear interpolation along AP between neighbouring sections, per (DV, ML) column. AP, V: (section, DV, ML), um."""
    V = np.where(np.isfinite(AP), V, np.nan); AP = np.where(np.isfinite(V), AP, np.nan)
    o = np.argsort(np.where(np.isfinite(AP), AP, 1e9), 0)
    AP, V = np.take_along_axis(AP, o, 0), np.take_along_axis(V, o, 0)
    out = np.full((len(centers),) + AP.shape[1:], np.nan)
    for k in range(len(AP) - 1):
        a0, a1, gap = AP[k], AP[k + 1], AP[k + 1] - AP[k]
        ok = np.isfinite(gap) & (gap > 0) & (gap <= MAXGAP)
        for i in np.flatnonzero((centers >= np.nanmin(np.where(ok, a0, np.nan), initial=1e9)) & (centers <= np.nanmax(np.where(ok, a1, np.nan), initial=-1))):
            q = ok & (a0 <= centers[i]) & (centers[i] <= a1)
            out[i][q] = V[k][q] + (V[k + 1][q] - V[k][q]) * ((centers[i] - a0[q]) / gap[q])
    return out


def pinholes(v):
    """Close holes up to about 4 cells (100 um) wide, which the warp opens where it stretches tissue; outer edges do not grow."""
    nb = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]
    grow = lambda m: np.any([np.roll(m, q, (0, 1)) for q in nb], 0)
    p = np.pad(v, 4, constant_values=np.nan); m = np.isfinite(p)
    c = ~grow(grow(~grow(grow(m))))                       # morphological closing
    for _ in range(3):
        ok = np.isfinite(p); n = sum(np.roll(ok, q, (0, 1)) for q in nb); t = sum(np.roll(np.nan_to_num(p), q, (0, 1)) for q in nb)
        p = np.where(~ok & c & (n > 0), t / np.maximum(n, 1), p)
    return p[4:-4, 4:-4]


def single_brains(layer):
    m = pd.read_pickle(CACHE / "lipid" / "meta.pkl").reset_index(drop=True); (OUT / "sections").mkdir(exist_ok=True)
    nap, ndv, nml = layer["shape"]; centers = np.arange(nap) * 200.0 + 100
    lab = LAB[2::4, 1::2, 1::2][:nap]; tissue = lab > 0
    out = []
    for sample, key in BRAINS:
        keep = ((m.Sample == sample) & m.xccf.notna() & m.yccf.notna() & m.zccf.notna()).to_numpy(); ix = np.flatnonzero(keep)
        um = m[["xccf", "yccf", "zccf"]].to_numpy()[ix] * 1000; sec = m.SectionID.to_numpy()[ix].astype(int); ids = sorted(set(sec))
        S, secs = [], []
        for sid in ids:
            q = np.flatnonzero(sec == sid); p = um[q]
            c, *_ = np.linalg.lstsq(np.c_[np.ones(len(p)), p[:, 1] - 4000, p[:, 2] - 5700], p[:, 0], rcond=None)
            res = np.abs(p[:, 0] - np.c_[np.ones(len(p)), p[:, 1] - 4000, p[:, 2] - 5700] @ c).max()
            assert res < 100, (sid, res)
            secs.append(dict(id=int(sid), ap=round(float(c[0]), 1), dv=round(float(c[1]), 4), ml=round(float(c[2]), 4), px=len(q)))
            S.append((q, np.ravel_multi_index(tuple((p[:, 1:] // 100).astype(int).T), (ndv, nml)),
                      np.ravel_multi_index(tuple((p[:, 1:] // 25).astype(int).T), (ndv * 4, nml * 4))))
        cnt = np.array([np.bincount(c, minlength=ndv * nml) for _, c, _ in S])
        AP = np.array([np.bincount(c, um[q, 0], ndv * nml) for q, c, _ in S]); AP = np.where(cnt >= 3, AP / np.maximum(cnt, 1), np.nan).reshape(-1, ndv, nml)
        vox = np.ravel_multi_index(((um[:, 0] // 200).astype(int).clip(0, nap - 1), (um[:, 1] // 100).astype(int), (um[:, 2] // 100).astype(int)), (nap, ndv, nml))
        files, cov = [], []
        for k, ch in enumerate(layer["channels"]):
            a = lipid_column(ch["name"])[ix].astype(float)
            top = np.array([np.quantile(a[q], .98) for q, _, _ in S]); dead = top < .25 * np.median(top)
            V = np.array([np.bincount(c, a[q], ndv * nml) for q, c, _ in S]); V = np.where(cnt >= 3, V / np.maximum(cnt, 1), np.nan).reshape(-1, ndv, nml); V[dead] = np.nan
            est = fill_columns(AP, V, centers)
            g = ~np.isin(sec, np.array(ids)[dead])
            n = np.bincount(vox[g], minlength=nap * ndv * nml); meas = np.where(n >= 4, np.bincount(vox[g], a[g], nap * ndv * nml) / np.maximum(n, 1), np.nan).reshape(nap, ndv, nml)
            f = lambda v: np.round(np.clip((v - ch["lo"]) / (ch["hi"] - ch["lo"]), 0, 1) * 126)
            u = np.zeros(meas.shape, np.uint8); e = np.isfinite(est) & tissue; u[e] = 128 + f(est[e]); o = np.isfinite(meas); u[o] = 1 + f(meas[o])
            name = f"lipid_{k}_{key}.bin.gz"; (OUT / name).write_bytes(gzip.compress(u.tobytes(), 9, mtime=0)); files.append(name)
            cov.append(((u > 0) & (u < 128) & tissue).sum() / tissue.sum()); cov.append(((u > 127) & tissue).sum() / tissue.sum())
            # leave one section out and predict it from its neighbours, where those are at most MAXGAP apart
            rs, er, fl = [], [], []
            for i in range(1, len(S) - 1):
                if dead[i - 1:i + 2].any(): continue
                lo_, hi_ = AP[i - 1], AP[i + 1]; w = (AP[i] - lo_) / (hi_ - lo_)
                q = (hi_ - lo_ <= MAXGAP) & (w > 0) & (w < 1) & np.isfinite(V[i]) & np.isfinite(V[i - 1]) & np.isfinite(V[i + 1])
                if q.sum() < 500: continue
                pr = V[i - 1][q] * (1 - w[q]) + V[i + 1][q] * w[q]; t = V[i][q]
                rs.append(np.corrcoef(pr, t)[0, 1]); er.append(np.median(np.abs(pr - t)) / np.median(t)); fl.append(np.ptp(np.quantile(t, [.1, .9])))
            ch.setdefault("loo", {})[key] = [round(float(np.median(rs)), 2), round(float(np.median(er)), 2), len(rs)]
            for (q, _, fine), sc, dd in zip(S, secs, dead):
                if dd: continue
                nn = np.bincount(fine, minlength=ndv * nml * 16); im = np.where(nn > 0, np.bincount(fine, a[q], ndv * nml * 16) / np.maximum(nn, 1), np.nan).reshape(ndv * 4, nml * 4)
                im = pinholes(im); w8 = np.zeros(im.shape, np.uint8); ok = np.isfinite(im)
                w8[ok] = 1 + np.round(np.clip((im[ok] - ch["lo"]) / (ch["hi"] - ch["lo"]), 0, 1) * 254)
                (OUT / "sections" / f"{sc['id']}_{k}.bin.gz").write_bytes(gzip.compress(w8.tobytes(), 9, mtime=0))
            for sc, dd in zip(secs, dead):
                if dd: sc.setdefault("drop", []).append(k)
            print(f"  {key} {ch['name']:16s} measured {cov[-2]:.2f} estimated {cov[-1]:.2f}  held-out sections r {ch['loo'][key][0]}  median error {ch['loo'][key][1]:.0%}  n {len(rs)}")
        out.append(dict(key=key, sample=sample, files=files, sections=secs, measured=round(float(np.mean(cov[::2])), 2), estimated=round(float(np.mean(cov[1::2])), 2)))
    layer["brains"] = out; layer["maxgap"] = MAXGAP; layer["secshape"] = [ndv * 4, nml * 4]


def genes():
    shape = (67, 41, 58); ch = []
    lab = LAB[1::2, 1::2, 1::2]                                                  # 100 um sampling of the labels
    ii = np.stack(np.nonzero(lab)); l = lab[tuple(ii)].astype(int); g = (ii * 100 + 50) // 200
    g = np.minimum(g, np.array(shape)[:, None] - 1)
    for k, (n, exp, col, on) in enumerate(GENES):
        f = CACHE / "ish" / f"{n}.npy"
        if not f.exists():
            z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(f"http://api.brain-map.org/grid_data/download/{exp}?include=energy", timeout=120).read()))
            np.save(f, np.frombuffer(z.read("energy.raw"), "<f4").reshape(58, 41, 67))
        v = np.load(f).transpose(2, 1, 0).astype(float); v[v < 0] = np.nan       # stored ML, DV, AP
        x = v[tuple(g)]; ok = np.isfinite(x)
        S, N = roll(l[ok], x[ok]); _, T = roll(l, np.ones(len(l)))
        mean = np.where(N >= np.maximum(8, .3 * T), S / np.maximum(N, 1), np.nan)   # region needs 30% coverage
        hi = float(np.nanpercentile(x, 99.5))
        outside = np.ones(shape, bool); outside[tuple(g)] = False
        v[outside] = np.nan
        ch.append(dict(name=n, exp=exp, color=col, on=on, file=write("gene", k, v, 0.0, hi), lo=0.0, hi=hi,
                       mean=[None if not np.isfinite(y) else float(f"{y:.4g}") for y in mean]))
        print(f"  {n:8s} coverage {ok.mean():.2f} regions {np.isfinite(mean).sum()}")
    return dict(key="gene", shape=shape, voxel=[200, 200, 200], mice=None, channels=ch)


if __name__ == "__main__":
    L, G = lipids(), genes(); single_brains(L)
    json.dump(dict(layers=[L, G]), open(OUT / "atlases.json", "w", encoding="utf8"), separators=(",", ":"), allow_nan=False)
    acr = [r["acronym"] for r in R]
    for lay in (L, G):                                                            # sanity: where is each channel highest?
        for c in lay["channels"]:
            o = sorted((m, a) for m, a, r in zip(c["mean"], acr, R) if m is not None and r["level"] == 1)
            print(f"{c['name']:16s}", "top", [a for _, a in o[::-1][:3]], "low", [a for _, a in o[:2]])
    print(sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()) / 1e6, "MB")
