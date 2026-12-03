import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { buildContours } from './contours.js?v=2';
import { I18N, REGION_NAMES } from './i18n.js?v=9';

const $ = s => document.querySelector(s);
const state = {
  cond:'young', diff:false, axis:'coronal', t:0.1, clip:true, sel:null, path:null, focus:3,
  colorBy:'anatomy', outlines:true, view:'atlas',
  lang: localStorage.getItem('gba.lang') || 'en',
  theme: localStorage.getItem('gba.theme') || 'dark',
};
const REDUCED = matchMedia('(prefers-reduced-motion: reduce)').matches;
const COMPACT = matchMedia('(max-width: 900px), (max-height: 520px)');   // same query as the CSS
const TOUCH = matchMedia('(hover: none), (pointer: coarse)').matches;     // touch wording for hints
const t = k => (TOUCH ? I18N[state.lang][k+'.touch'] : null) ?? I18N[state.lang][k] ?? I18N.en[k] ?? k;
document.querySelectorAll('[data-i18n]').forEach(el => el.textContent = t(el.dataset.i18n));

/* ============================================================
   Load Allen CCFv3 assets (built by pipeline/build_ccf_assets.py)
   ============================================================ */
async function gunzipMaybe(buf) {
  const u = new Uint8Array(buf);
  if (u[0] === 0x1f && u[1] === 0x8b) {   // some hosts already strip gzip; only decompress if still compressed
    return new Uint8Array(await new Response(new Blob([u]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
  }
  return u;
}
// Loading screen: bytes received (after decompression) against the known file sizes
const FILES = { 'data/brain.glb':8497948, 'data/labels50.bin.gz':465256, 'data/regions.json':29708, 'data/pathways.json':775729 };
const TOTAL = Object.values(FILES).reduce((a, b) => a + b), got = {};
function bootProgress(f) {
  const p = Math.min(1, f);
  $('#bootBar').style.transform = `scaleX(${p})`; $('#bootPct').textContent = Math.round(p*100) + '%';
}
async function load(url) {
  const res = await fetch(url + '?v=9');
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  const parts = [], rd = res.body.getReader(); let n = 0;
  for (;;) {
    const { done, value } = await rd.read(); if (done) break;
    parts.push(value); n += value.length;
    got[url] = Math.min(n, FILES[url]);
    bootProgress(0.92 * Object.values(got).reduce((a, b) => a + b) / TOTAL);
  }
  const out = new Uint8Array(n); let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out.buffer;
}
const asJSON = b => JSON.parse(new TextDecoder().decode(b));
const [META, LAB, GLTF, PW] = await Promise.all([
  load('data/regions.json').then(asJSON),
  load('data/labels50.bin.gz').then(gunzipMaybe),
  load('data/brain.glb').then(b => new GLTFLoader().parseAsync(b, 'data/')),
  load('data/pathways.json').then(asJSON),
]);
// let the screen repaint before each heavy step (timeout too, because hidden tabs get no frames)
const paint = f => { bootProgress(f); return new Promise(r => { setTimeout(r, 60); requestAnimationFrame(() => setTimeout(r)); }); };
$('#bootText').textContent = t('building');
await paint(0.94);
const S = META.scale_per_um;
const [APc, DVc, MLc] = META.center_um_ap_dv_ml;
const [NA, ND, NM] = META.labels50.shape_ap_dv_ml;
const VU = META.labels50.voxel_um;
const B = META.bounds;   // scene half-extents

// scene (x,y,z) <-> CCF um.  x = (MLc-ML)S, y = (DVc-DV)S, z = (APc-AP)S
const toCCF = (x, y, z) => [APc - z/S, DVc - y/S, MLc - x/S];
const labelAt = (i, j, k) => (i < 0 || j < 0 || k < 0 || i >= NA || j >= ND || k >= NM) ? 0 : LAB[(i*ND + j)*NM + k];
function regionAt(x, y, z) {   // finest listed region label (1-based), 0 = outside
  const [ap, dv, ml] = toCCF(x, y, z);
  return labelAt(Math.floor(ap/VU), Math.floor(dv/VU), Math.floor(ml/VU));
}

/* ============================================================
   Region hierarchy: 0 root, level-1 divisions, level-2 subregions
   ============================================================ */
const RM = META.regions;                 // RM[i].index === i + 1
const NREG = RM.length + 1;              // label values 0..NREG-1
const ROOT = 0;
const parentOf = i => RM[i].parent - 1;  // -1 for root
const divOf = i => RM[i].level === 2 ? parentOf(i) : i;
const CHILDREN = RM.map(() => []);
RM.forEach((r, i) => { if (r.level === 2) CHILDREN[parentOf(i)].push(i); });
const cap = s => s.charAt(0).toUpperCase() + s.slice(1);
const rname = r => r.level === 2
  ? (REGION_NAMES[state.lang]?.[r.acronym] ?? cap(r.name))
  : (I18N[state.lang]['region.'+r.acronym+'.name'] ?? I18N.en['region.'+r.acronym+'.name'] ?? r.name);
const rdesc = r => r.level === 2
  ? t('card.subDesc').replace('{p}', rname(RM[r.parent - 1]))
  : t('region.'+r.acronym+'.desc');

// Which division is "open" (showing its subregions) for the current selection
const expanded = () => state.sel == null || RM[state.sel].level === 0 ? -1 : divOf(state.sel);
const PATHS = Object.fromEntries(PW.pathways.map(p => [p.key, { ...p, set:new Set([...p.src, ...p.links.map(l => l.t)]) }]));
const curPath = () => state.path == null ? null : PATHS[state.path];
const isShown = i => curPath() ? RM[i].level < 2 || curPath().set.has(i) : RM[i].level === 0 || (RM[i].level === 1 ? i !== expanded() || !CHILDREN[i].length : parentOf(i) === expanded());
const inSel = d => curPath() ? curPath().set.has(d) : state.sel == null || state.sel === ROOT || d === state.sel || (d >= 0 && parentOf(d) === state.sel);
// finest label -> region index to display at the current drill-down level
const DISP = new Int16Array(NREG);
function updateDisp() {
  const ex = expanded();
  DISP[0] = -1;
  for (let L = 1; L < NREG; L++) {
    const i = L - 1;
    DISP[L] = RM[i].level === 2 && parentOf(i) !== ex && !curPath()?.set.has(i) ? parentOf(i) : i;
  }
}
updateDisp();

/* ============================================================
   Synthetic channel model on real anatomy (stand-in for registered OME-Zarr)
   ============================================================ */
let CHANNELS = [
  { name:'DAPI',             kind:'nuclear', color:[0.32,0.50,1.00], gain:1.3, on:true  },
  { name:'NeuN',             kind:'protein', color:[0.25,0.88,0.55], gain:1.5, on:false },
  { name:'GFAP',             kind:'protein', color:[1.00,0.70,0.15], gain:1.6, on:true  },
  { name:'α2,6-Sia (SNA)',   kind:'glycan',  color:[1.00,0.32,0.86], gain:1.5, on:true  },
  { name:'Core Fuc (AAL)',   kind:'glycan',  color:[0.20,0.84,1.00], gain:1.6, on:false },
  { name:'High-Man (ConA)',  kind:'glycan',  color:[1.00,0.38,0.30], gain:1.6, on:false },
];
const GNC = CHANNELS.length, MAXC = 32;   // glycan channels; buffer size for any layer
let NC = GNC;
const REV = [0, 0.3, 0.6, 0.7, 0.25, 0.5];   // fraction of the aging effect reversed by treatment
const COND = { young:{a:0,t:0}, aged:{a:1,t:0}, treated:{a:1,t:1} };
const COND_KEYS = ['young','aged','treated'];
const hex = c => '#' + c.color.map(v => Math.round(v*255).toString(16).padStart(2,'0')).join('');

//                     DAPI  NeuN  GFAP  SNA   Fuc   Man          aging effect (added at aged)
const PROFILES = {
  root:          { base:[.50, .20, .20, .25, .20, .25], age:[0, 0, .10, -.04, .04, .10] },
  Isocortex:     { base:[.55, .70, .14, .36, .24, .30], age:[0, -.06, .14, -.06, .04, .12] },
  OLF:           { base:[.75, .55, .18, .46, .30, .34], age:[0, -.04, .10, -.08, .03, .10] },
  HPF:           { base:[.70, .60, .18, .62, .24, .30], age:[0, -.16, .46, -.32, .05, .12] },
  CTXsp:         { base:[.55, .50, .16, .34, .26, .30], age:[0, -.05, .12, -.06, .04, .10] },
  STR:           { base:[.55, .46, .14, .30, .50, .28], age:[0, -.06, .12, -.04, .36, .10] },
  PAL:           { base:[.45, .30, .26, .24, .34, .26], age:[0, -.04, .16, -.04, .14, .10] },
  TH:            { base:[.55, .50, .18, .30, .26, .42], age:[0, -.05, .14, -.05, .05, .18] },
  HY:            { base:[.60, .40, .30, .42, .24, .30], age:[0, -.05, .22, -.08, .04, .10] },
  MB:            { base:[.50, .40, .24, .28, .26, .30], age:[0, -.04, .14, -.04, .05, .10] },
  P:             { base:[.45, .30, .36, .22, .30, .28], age:[0, -.03, .16, -.03, .06, .10] },
  MY:            { base:[.45, .30, .36, .22, .30, .28], age:[0, -.03, .16, -.03, .06, .10] },
  CB:            { base:[.90, .62, .18, .30, .22, .46], age:[0, -.08, .12, -.14, .04, .10] },
  'fiber tracts':{ base:[.30, .05, .50, .14, .20, .22], age:[0, 0, .22, -.02, .05, .16] },
  VS:            { base:[.05, .02, .05, .04, .04, .04], age:[0, 0, 0, 0, 0, 0] },
  // hand-tuned subregions; others inherit their division's profile with a small deterministic jitter
  DG:            { base:[.98, .78, .16, .72, .22, .30], age:[0, -.20, .50, -.38, .05, .12] },
  CA1:           { base:[.78, .72, .16, .66, .24, .30], age:[0, -.22, .48, -.36, .05, .12] },
  CA3:           { base:[.74, .66, .18, .58, .24, .32], age:[0, -.14, .40, -.28, .05, .12] },
  MOB:           { base:[.95, .50, .20, .50, .30, .34], age:[0, -.04, .14, -.10, .03, .10] },
  HEM:           { base:[.95, .64, .16, .30, .22, .48], age:[0, -.08, .12, -.14, .04, .10] },
  VERM:          { base:[.95, .64, .18, .30, .22, .48], age:[0, -.08, .14, -.16, .04, .10] },
  CBN:           { base:[.45, .55, .28, .26, .26, .36], age:[0, -.06, .18, -.06, .05, .12] },
  CP:            { base:[.55, .48, .14, .30, .54, .28], age:[0, -.06, .12, -.04, .40, .10] },
  SCH:           { base:[.80, .50, .30, .50, .24, .30], age:[0, -.06, .26, -.10, .04, .10] },
};
const hash01 = s => { let h = 2166136261; for (const ch of s) { h ^= ch.charCodeAt(0); h = Math.imul(h, 16777619); } return (h >>> 0) / 4294967295; };
const BASE = new Float32Array(NREG*GNC), AGE = new Float32Array(NREG*GNC), TIS = new Uint8Array(NREG);
RM.forEach((r, i) => {
  let p = PROFILES[r.acronym];
  if (!p) {
    const q = PROFILES[RM[divOf(i)].acronym] || PROFILES.root;
    p = r.level === 2
      ? { base:q.base.map((v, c) => v*(0.8 + 0.4*hash01(r.acronym + c))), age:q.age.map((v, c) => v*(0.7 + 0.6*hash01(r.acronym + 'a' + c))) }
      : q;
  }
  BASE.set(p.base, r.index*GNC); AGE.set(p.age, r.index*GNC);
  TIS[r.index] = RM[divOf(i)].acronym === 'VS' ? 0 : 1;   // ventricles render as voids
});

const N = 32, G = new Float32Array(N*N*N);
{ let s = 7; for (let i = 0; i < G.length; i++) { s = (s*16807) % 2147483647; G[i] = s/2147483647; } }
function vnoise(x, y, z) {
  const xi = Math.floor(x), yi = Math.floor(y), zi = Math.floor(z);
  const xf = x-xi, yf = y-yi, zf = z-zi;
  const u = xf*xf*(3-2*xf), v = yf*yf*(3-2*yf), w = zf*zf*(3-2*zf);
  const x0 = ((xi%N)+N)%N, y0 = ((yi%N)+N)%N, z0 = ((zi%N)+N)%N;
  const x1 = (x0+1)%N, y1 = (y0+1)%N, z1 = (z0+1)%N;
  const g = (a,b,c) => G[a + N*(b + N*c)];
  const c00 = g(x0,y0,z0)*(1-u) + g(x1,y0,z0)*u, c10 = g(x0,y1,z0)*(1-u) + g(x1,y1,z0)*u;
  const c01 = g(x0,y0,z1)*(1-u) + g(x1,y0,z1)*u, c11 = g(x0,y1,z1)*(1-u) + g(x1,y1,z1)*u;
  return ((c00*(1-v) + c10*v)*(1-w) + (c01*(1-v) + c11*v)*w);
}
const smooth = (a, b, x) => { const k = Math.min(1, Math.max(0, (x-a)/(b-a))); return k*k*(3-2*k); };
const clamp01 = v => v < 0 ? 0 : v > 1 ? 1 : v;

// Condition-independent parts of a sample: blended base/age profiles and texture
const PB = new Float32Array(GNC), PA = new Float32Array(GNC), PT = new Float32Array(GNC);
function sampleParts(x, y, z) {
  const [ap, dv, ml] = toCCF(x, y, z);
  const a = ap/VU - 0.5, d = dv/VU - 0.5, m = ml/VU - 0.5;
  const a0 = Math.floor(a), d0 = Math.floor(d), m0 = Math.floor(m);
  const fa = a-a0, fd = d-d0, fm = m-m0;
  PB.fill(0); PA.fill(0); let tis = 0;
  for (let c = 0; c < 8; c++) {
    const L = labelAt(a0 + (c&1), d0 + ((c>>1)&1), m0 + ((c>>2)&1));
    if (!TIS[L]) continue;
    const w = ((c&1) ? fa : 1-fa) * ((c&2) ? fd : 1-fd) * ((c&4) ? fm : 1-fm);
    tis += w;
    for (let ch = 0; ch < GNC; ch++) { PB[ch] += BASE[L*GNC+ch]*w; PA[ch] += AGE[L*GNC+ch]*w; }
  }
  if (tis < 0.02) return tis;
  for (let ch = 0; ch < GNC; ch++) { PB[ch] /= tis; PA[ch] /= tis; }
  const xr = 0.74*x + 0.52*y + 0.42*z, yr = -0.6*x + 0.78*y + 0.17*z, zr = -0.3*x - 0.35*y + 0.89*z;
  const nuc = smooth(0.66, 0.78, 0.65*vnoise(xr*46+3, yr*46, zr*46) + 0.35*vnoise(yr*83, zr*83+9, xr*83));
  const fib = 0.6*vnoise(xr*11+11, yr*11+5, zr*11) + 0.4*vnoise(zr*27, xr*27+4, yr*27);
  const low = vnoise(xr*3+20, yr*3, zr*3+7);
  PT[0] = 0.12 + 1.1*nuc; PT[1] = 0.3 + 0.9*nuc; PT[2] = 0.35 + 0.9*fib*fib*1.6;
  PT[3] = 0.72 + 0.5*low; PT[4] = 0.72 + 0.5*low; PT[5] = 0.75 + 0.4*fib;
  return tis;
}
function partsToCond(cond, out) {
  for (let ch = 0; ch < GNC; ch++) {
    const e = cond.a * (1 - cond.t * REV[ch]);
    out[ch] = clamp01((PB[ch] + e*PA[ch]) * PT[ch] * 0.75);
  }
}
// Measured volumes (Lipids, Genes): trilinear over the voxels that hold data, NaN where none do
let estShare = 0;                             // share of the last sample that is estimated, over the visible channels
function sampleVol(x, y, z, out, sec = null) {
  estShare = 0;
  if (sec) return sampleSec(x, y, sec, out);
  const one = layer.brains && layer.brain !== 'all'; let eAll = 0, wAll = 0;
  const [ap, dv, ml] = toCCF(x, y, z), [va, vd, vm] = layer.voxel, [na, nd, nm] = layer.shape;
  const a = ap/va - 0.5, d = dv/vd - 0.5, m = ml/vm - 0.5, a0 = Math.floor(a), d0 = Math.floor(d), m0 = Math.floor(m);
  for (let ch = 0; ch < NC; ch++) {
    const V = volOf(CHANNELS[ch]); out[ch] = NaN; if (!V) continue;
    let s = 0, ws = 0, we = 0;
    for (let c = 0; c < 8; c++) {
      const i = a0 + (c&1), j = d0 + ((c>>1)&1), k = m0 + ((c>>2)&1);
      if (i < 0 || j < 0 || k < 0 || i >= na || j >= nd || k >= nm) continue;
      const u = V[(i*nd + j)*nm + k]; if (!u) continue;
      const w = ((c&1) ? a-a0 : 1-a+a0) * ((c&2) ? d-d0 : 1-d+d0) * ((c&4) ? m-m0 : 1-m+m0);
      if (!one) s += w*(u-1)/254;             // single brains: 1-127 measured, 128-254 estimated between sections
      else if (u < 128) s += w*(u-1)/126;
      else if (layer.est) { s += w*(u-128)/126; we += w; }
      else continue;
      ws += w;
    }
    if (CHANNELS[ch].on) { eAll += we; wAll += ws; }
    if (ws > 0.35) out[ch] = s/ws;        // mostly outside measured voxels: say nothing
  }
  if (wAll) estShare = eAll/wAll;
}
// A real section on its own plane, 25 um
function sampleSec(x, y, sec, out) {
  const [, dv, ml] = toCCF(x, y, 0), [nd, nm] = layer.secshape, d = dv/25 - 0.5, m = ml/25 - 0.5, d0 = Math.floor(d), m0 = Math.floor(m);
  for (let ch = 0; ch < NC; ch++) {
    const V = CHANNELS[ch].secs?.[sec.id]; out[ch] = NaN; if (!(V instanceof Uint8Array)) continue;
    let s = 0, ws = 0;
    for (let c = 0; c < 4; c++) {
      const j = d0 + (c&1), k = m0 + (c>>1); if (j < 0 || k < 0 || j >= nd || k >= nm) continue;
      const u = V[j*nm + k]; if (!u) continue;
      const w = ((c&1) ? d-d0 : 1-d+d0) * ((c>>1) ? m-m0 : 1-m+m0); s += w*(u-1)/254; ws += w;
    }
    if (ws > 0.35) out[ch] = s/ws;
  }
}
function nearTissue(x, y, z) {
  const [ap, dv, ml] = toCCF(x, y, z), a = Math.floor(ap/VU - 0.5), d = Math.floor(dv/VU - 0.5), m = Math.floor(ml/VU - 0.5);
  for (let c = 0; c < 8; c++) if (TIS[labelAt(a + (c&1), d + ((c>>1)&1), m + ((c>>2)&1))]) return true;
  return false;
}
function sample(x, y, z, cond, out) {
  if (layer.vol) { sampleVol(x, y, z, out, readySec()); return TIS[regionAt(x, y, z)]; }
  const tis = sampleParts(x, y, z);
  if (tis < 0.5) { out.fill(0); return tis; }
  partsToCond(cond, out);
  return tis;
}

// Per-region means per condition (sparse voxel grid) → info cards & 3D coloring
let STATS = RM.map(() => ({}));
let STAT_MAX = new Array(NC).fill(0), STAT_MIN = new Array(NC).fill(Infinity);
{
  const STEP = 3, tmp = new Float32Array(NC);
  const sum = Object.fromEntries(COND_KEYS.map(k => [k, RM.map(() => new Float64Array(NC))]));
  const cnt = new Array(RM.length).fill(0);
  for (let i = 0; i < NA; i += STEP) for (let j = 0; j < ND; j += STEP) for (let m = 0; m < NM; m += STEP) {
    const L = LAB[(i*ND + j)*NM + m]; if (!L || !TIS[L]) continue;
    const ap = (i+0.5)*VU, dv = (j+0.5)*VU, ml = (m+0.5)*VU;
    if (sampleParts((MLc-ml)*S, (DVc-dv)*S, (APc-ap)*S) < 0.5) continue;
    const r = L - 1, targets = [ROOT];
    if (r !== ROOT) targets.push(r);
    if (RM[r].level === 2) targets.push(parentOf(r));
    for (const k of COND_KEYS) {
      partsToCond(COND[k], tmp);
      for (const g of targets) for (let c = 0; c < NC; c++) sum[k][g][c] += tmp[c];
    }
    for (const g of targets) cnt[g]++;
  }
  const order = RM.map((_, i) => i).sort((a, b) => RM[a].level - RM[b].level);   // parents first, for fallbacks
  for (const r of order) for (const k of COND_KEYS) {
    STATS[r][k] = cnt[r] ? Array.from(sum[k][r], v => v / cnt[r]) : (STATS[Math.max(0, parentOf(r))][k] || new Array(NC).fill(0)).slice();
    if (r !== ROOT && TIS[r+1]) STATS[r][k].forEach((v, c) => { STAT_MAX[c] = Math.max(STAT_MAX[c], v); STAT_MIN[c] = Math.min(STAT_MIN[c], v); });
  }
}

// Data layers. Glycans are the synthetic demo; Lipids and Genes are measured public atlases of young adult mice,
// loaded only when opened (pipeline/build_atlases.py).
const LAYERS = { glycan:{ key:'glycan', channels:CHANNELS, stats:STATS, max:STAT_MAX, min:STAT_MIN, focus:3 } };
let layer = LAYERS.glycan, layerJob = 0;
const getAtlas = async f => { const r = await fetch(`data/atlases/${f}?v=9`); if (!r.ok) throw new Error(`${f}: ${r.status}`); return r; };
let atlasIndex = null;
async function buildLayers() {
  atlasIndex ??= getAtlas('atlases.json').then(r => r.json()).catch(e => { atlasIndex = null; throw e; });
  for (const L of (await atlasIndex).layers) {
    if (LAYERS[L.key]) continue;
    const ch = L.channels.map(c => ({ ...c, kind:L.key, on:!!c.on, gain:L.key === 'lipid' ? 0.6 : 1, color:[1, 3, 5].map(k => parseInt(c.color.slice(k, k+2), 16)/255) }));
    const stats = RM.map((_, i) => { const v = ch.map(c => c.mean[i] == null ? NaN : (c.mean[i]-c.lo)/(c.hi-c.lo)); return { young:v, aged:v, treated:v }; });
    const col = c => RM.map((r, i) => r.level && TIS[i+1] ? stats[i].young[c] : NaN).filter(Number.isFinite);
    LAYERS[L.key] = { key:L.key, vol:true, voxel:L.voxel, shape:L.shape, mice:L.mice, channels:ch, stats, max:ch.map((_, c) => Math.max(...col(c))), min:ch.map((_, c) => Math.min(...col(c))), focus:0,
      brains:L.brains, brain:L.brains?.[0].key, est:true, snap:true, secshape:L.secshape };
  }
}
const brainOf = L => L.brains?.find(b => b.key === L.brain);
const volOf = c => { const v = c.vols?.[layer.brain ?? 'all']; return v instanceof Uint8Array ? v : null; };
// volumes and section images: fetched once, the promise is kept until the bytes replace it
function fetchInto(store, key, file) {
  if (store[key] === undefined) store[key] = getAtlas(file).then(r => r.arrayBuffer()).then(gunzipMaybe).then(u => store[key] = u).catch(e => { delete store[key]; throw e; });
  return store[key];
}
function loadVol(c, L = layer) {
  const i = L.channels.indexOf(c), b = brainOf(L);
  return fetchInto(c.vols ??= {}, L.brain ?? 'all', b ? b.files[i] : c.file);
}
const shownChans = L => L.channels.filter((c, i) => c.on || i === L.focus);
async function applyBrain() {
  const L = layer, want = L.brain, msg = $('#layerMsg');
  msg.textContent = t('layer.loading'); renderBrain();
  try { await Promise.all(shownChans(L).map(c => loadVol(c, L))); } catch (e) { console.error(e); if (layer === L) msg.textContent = t('layer.fail'); return; }
  if (layer !== L || L.brain !== want) return;
  msg.textContent = ''; refreshPlane();
}
function refreshPlane() { job = null; updatePlane(); needSlice = true; renderBrain(); }
// The real section this plane is showing: coronal, one brain, within SNAP um of the section's middle
const SNAP = 75;
function activeSec() {
  const b = layer.brains && layer.snap && state.axis === 'coronal' ? brainOf(layer) : null; if (!b) return null;
  const ap = AXES.coronal.toUm(planePos()); let best = null;
  for (const q of b.sections) if (Math.abs(q.ap - ap) <= SNAP && (!best || Math.abs(q.ap - ap) < Math.abs(best.ap - ap))) best = q;
  return best;
}
const secNeeds = q => layer.channels.filter((c, i) => c.on && !q.drop?.includes(i));
const secReady = q => secNeeds(q).every(c => c.secs?.[q.id] instanceof Uint8Array);
const readySec = () => { const q = activeSec(); return q && secReady(q) ? q : null; };
function loadSec(q) {
  const L = layer, need = secNeeds(q).filter(c => c.secs?.[q.id] === undefined); if (!need.length || q.failed) return;
  Promise.all(need.map(c => fetchInto(c.secs ??= {}, q.id, `sections/${q.id}_${L.channels.indexOf(c)}.bin.gz`)))
    .then(() => { if (layer === L && activeSec() === q) refreshPlane(); }, e => { console.error(e); q.failed = true; });
}
function stepSec(dir) {
  const b = brainOf(layer); if (!b) return;
  const ap = AXES.coronal.toUm(AXES.coronal.ext*0.98*state.t), list = b.sections.map(q => q.ap).sort((x, y) => x - y), now = activeSec()?.ap ?? ap;
  const to = dir > 0 ? list.find(x => x > now + 1) : list.reverse().find(x => x < now - 1); if (to === undefined) return;
  if (state.axis !== 'coronal') document.querySelector('[data-axis="coronal"]').click();
  layer.snap = true; state.t = (APc - to)*S / (AXES.coronal.ext*0.98); refreshPlane();
}
function renderBrain() {
  const row = $('#brainRow'), L = layer; row.hidden = !L.brains;
  if (!L.brains) return;
  const one = brainOf(L), c = CHANNELS[state.focus], e = one && c.loo?.[one.key];
  row.innerHTML = `<label class="mono">${t('brain')} <select id="brainSel">${[...L.brains.map(b => [b.key, t('brain.' + b.key).replace('{n}', b.sections.length)]), ['all', t('brain.all')]].map(([k, n]) => `<option value="${k}" ${k === L.brain ? 'selected' : ''}>${n}</option>`).join('')}</select></label>
    ${one ? `<label class="toggle"><input type="checkbox" id="estOn" ${L.est ? 'checked' : ''}><span>${t('est.toggle')}</span></label>
    <label class="toggle"><input type="checkbox" id="snapOn" ${L.snap ? 'checked' : ''}><span>${t('snap.toggle')}</span></label>
    <div class="secnav"><button class="btn" id="secPrev">← ${t('sec.prev')}</button><button class="btn" id="secNext">${t('sec.next')} →</button></div>
    <p class="note">${t('est.note')}${e ? ' ' + t('est.err').replace('{g}', c.name).replace('{r}', e[0].toFixed(2)).replace('{e}', Math.round(e[1]*100)).replace('{n}', e[2]) : ''}</p>` : ''}`;
  $('#brainSel').onchange = ev => { L.brain = ev.target.value; applyBrain(); };
  if (!one) return;
  $('#estOn').onchange = ev => { L.est = ev.target.checked; refreshPlane(); };
  $('#snapOn').onchange = ev => { L.snap = ev.target.checked; refreshPlane(); };
  $('#secPrev').onclick = () => stepSec(-1); $('#secNext').onclick = () => stepSec(1);
}
// What the plane is showing, written on the image itself
function planeTag() {
  const el = $('#planeTag'), q = activeSec(); let txt = '';
  if (layer.vol) txt = q && readySec() ? t('tag.real') : q ? t('tag.loading') : brainOf(layer) && layer.est ? t('tag.est') : t('tag.meas');
  el.textContent = $('#bigTag').textContent = txt; el.hidden = !txt; el.classList.toggle('real', !!(q && readySec()));
}

async function setLayer(k) {
  const id = ++layerJob, msg = $('#layerMsg');
  msg.textContent = ''; markLayer(k);
  if (k !== 'glycan') {
    msg.textContent = t('layer.loading');
    try {
      await buildLayers();
      await Promise.all(shownChans(LAYERS[k]).map(c => loadVol(c, LAYERS[k])));
    } catch (e) { console.error(e); if (id === layerJob) { msg.textContent = t('layer.fail'); markLayer(layer.key); } return; }
    if (id !== layerJob) return;
    msg.textContent = '';
  }
  layer.focus = state.focus; layer = LAYERS[k];
  CHANNELS = layer.channels; NC = CHANNELS.length; STATS = layer.stats; STAT_MAX = layer.max; STAT_MIN = layer.min; state.focus = layer.focus;
  if (layer.vol) { state.diff = false; $('#diff').checked = false; }
  document.body.classList.toggle('measured', !!layer.vol);      // one age group: the condition controls do not apply
  document.querySelectorAll('[data-cond], #diff').forEach(b => b.disabled = !!layer.vol);
  job = null; needSlice = true; updatePlane();
  renderLayer(); renderChannels(); updateColors(); renderCard(); leaveSection();
}
const markLayer = k => document.querySelectorAll('[data-layer]').forEach(b => b.classList.toggle('on', b.dataset.layer === k));
function renderLayer() {
  markLayer(layer.key);
  $('#badge').textContent = t('badge' + (layer.vol ? '.' + layer.key : ''));
  $('#layerNote').innerHTML = layer.vol ? t('layer.note.' + layer.key) : '';
  renderBrain();
}
// readouts in the source's own units
const realVal = (c, v) => Number.isFinite(v) ? (layer.vol ? (c.lo + v*(c.hi-c.lo)).toPrecision(2) : v.toFixed(2)) : '–';
const tagOf = c => layer.vol ? t(layer.key === 'lipid' ? 'cls.' + c.cls : 'g.' + c.name) : t('kind.' + c.kind);
const expLink = c => c.exp ? `<a href="https://mouse.brain-map.org/experiment/show/${c.exp}" target="_blank" rel="noopener">Allen #${c.exp} ↗</a>` : '';

/* ============================================================
   3D scene
   ============================================================ */
await paint(0.97);
const canvas = $('#gl');
const renderer = new THREE.WebGLRenderer({ canvas, antialias:true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.localClippingEnabled = true;
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(32, 1, 0.05, 100);
const HOME = new THREE.Vector3(3.3, 2.7, 6.2);
// narrow stages need more distance to fit the whole brain
const homePos = () => HOME.clone().multiplyScalar(Math.max(COMPACT.matches ? 0.8 : 1, Math.min(2, (COMPACT.matches ? 1.05 : 1.25) / camera.aspect)));
let atHome = true;
camera.position.copy(HOME);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true; controls.dampingFactor = 0.08;
controls.minDistance = 2.0; controls.maxDistance = 18;
controls.addEventListener('start', () => { atHome = false; camGoal.pos = null; });
scene.add(new THREE.HemisphereLight(0xffffff, 0x3a3a48, 1.2));
const key = new THREE.DirectionalLight(0xffffff, 1.7); key.position.set(3, 5, 4); scene.add(key);
const rim = new THREE.DirectionalLight(0x9fb4ff, 0.9); rim.position.set(-4, -2, -3); scene.add(rim);

// clipPlane keeps the part behind the section; ghostPlane keeps the part that was cut away
const clipPlane = new THREE.Plane(new THREE.Vector3(0, 0, -1), 0);
const ghostPlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
const meshByName = {};
GLTF.scene.traverse(o => { if (o.isMesh) meshByName[o.name] = meshByName[o.name] || o; if (o.isMesh && o.parent?.name) meshByName[o.parent.name] = meshByName[o.parent.name] || o; });
const NEUTRAL = new THREE.Color('#a8a296');
const REGIONS = RM.map((r, i) => {
  const isRoot = r.level === 0;
  const color = isRoot ? new THREE.Color('#d8d2c6') : new THREE.Color(r.color).lerp(NEUTRAL, 0.22);
  const mesh = meshByName['r' + r.index];
  if (!mesh) console.warn('missing mesh for', r.acronym);
  const mat = new THREE.MeshStandardMaterial({
    color, roughness:0.5, metalness:0.04, transparent:true, opacity:0,
    clippingPlanes:[clipPlane], side: isRoot ? THREE.DoubleSide : THREE.FrontSide, depthWrite:!isRoot,
  });
  mesh.material = mat;
  mesh.geometry.computeVertexNormals();
  mesh.renderOrder = isRoot ? 2 : 1;
  mesh.visible = false;
  const ghostMat = new THREE.MeshLambertMaterial({
    color, transparent:true, opacity:0, depthWrite:false, clippingPlanes:[ghostPlane],
    side: isRoot ? THREE.DoubleSide : THREE.FrontSide,
  });
  const ghost = new THREE.Mesh(mesh.geometry, ghostMat);
  ghost.renderOrder = 3; ghost.visible = false;
  const sRGB = {}; color.getRGB(sRGB, THREE.SRGBColorSpace);
  return { ...r, key:r.acronym, i, mesh, mat, ghost, ghostMat, base:color, rgb:[sRGB.r, sRGB.g, sRGB.b],
           center:new THREE.Vector3(...r.centroid), targetColor:color.clone(), targetEmissive:new THREE.Color(0) };
});
REGIONS.forEach(r => {
  r.mesh.removeFromParent(); r.mesh.position.set(0, 0, 0); r.mesh.rotation.set(0, 0, 0); r.mesh.scale.set(1, 1, 1);
  scene.add(r.mesh); scene.add(r.ghost);
});

// Section plane carrying a 2D image as a texture: fluorescence (Channels) or atlas colors (Anatomy)
const sliceCanvas = $('#slice2d');
const texCanvas = document.createElement('canvas');   // image on the cut face
let planeTex = null;
const planeMat = new THREE.MeshBasicMaterial({ side:THREE.DoubleSide, alphaTest:0.5, alphaToCoverage:true });
const planeMesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), planeMat);
const frame = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.PlaneGeometry(1, 1)),
  new THREE.LineBasicMaterial({ color:0xd8b676, transparent:true, opacity:0.7 }));
planeMesh.add(frame); scene.add(planeMesh);
const marker = new THREE.Mesh(new THREE.SphereGeometry(0.03, 16, 12), new THREE.MeshBasicMaterial({ color:0xffffff, depthTest:false }));
marker.renderOrder = 10; marker.visible = false; scene.add(marker);
function rebuildTex() {
  planeTex?.dispose();
  planeTex = new THREE.CanvasTexture(texCanvas);
  planeTex.colorSpace = THREE.SRGBColorSpace;
  planeTex.anisotropy = renderer.capabilities.getMaxAnisotropy();
  planeMat.map = planeTex; planeMat.needsUpdate = true;
}

const M = 1.04, E = { x:B.x*M, y:B.y*M, z:B.z*M };
const AXES = {
  coronal:   { n:[0,0,-1], ext:B.z, w:2*E.x, h:2*E.y, rot:[0,0,0],          map:(u,v,p)=>[-E.x+2*E.x*u, E.y-2*E.y*v, p], at:p=>[0,0,p], ccf:'AP', toUm:p=>APc-p/S,
               cols:NM, rows:ND, uv:(c,r)=>[((MLc-c*VU)*S+E.x)/(2*E.x), (E.y-(DVc-r*VU)*S)/(2*E.y)], lab:(c,r,q)=>labelAt(q,r,c) },
  sagittal:  { n:[-1,0,0], ext:B.x, w:2*E.z, h:2*E.y, rot:[0,Math.PI/2,0],  map:(u,v,p)=>[p, E.y-2*E.y*v, E.z-2*E.z*u], at:p=>[p,0,0], ccf:'ML', toUm:p=>MLc-p/S,
               cols:NA, rows:ND, uv:(c,r)=>[(E.z-(APc-c*VU)*S)/(2*E.z), (E.y-(DVc-r*VU)*S)/(2*E.y)], lab:(c,r,q)=>labelAt(c,r,q) },
  horizontal:{ n:[0,-1,0], ext:B.y, w:2*E.x, h:2*E.z, rot:[-Math.PI/2,0,0], map:(u,v,p)=>[-E.x+2*E.x*u, p, -E.z+2*E.z*v], at:p=>[0,p,0], ccf:'DV', toUm:p=>DVc-p/S,
               cols:NM, rows:NA, uv:(c,r)=>[((MLc-c*VU)*S+E.x)/(2*E.x), ((APc-r*VU)*S+E.z)/(2*E.z)], lab:(c,r,q)=>labelAt(r,q,c) },
};
// A tilted section: same view box as a coronal plane, with AP = ap + dv*(DV-4000) + ml*(ML-5700)
function secAxis(q) {
  if (q.axis) return q.axis;
  const zc = (APc - q.ap)*S, len = Math.hypot(q.ml, q.dv, 1);
  return q.axis = { ...AXES.coronal, sec:q, zc, len, n:[q.ml/len, q.dv/len, -1/len], toUm:() => q.ap,
    map:(u, v) => { const x = -E.x+2*E.x*u, y = E.y-2*E.y*v; return [x, y, zc + q.dv*y + q.ml*x]; },
    lab:(c, r) => labelAt(Math.floor((q.ap + q.dv*((r+0.5)*VU-4000) + q.ml*((c+0.5)*VU-5700))/VU), r, c) };
}
const ax = () => { const q = activeSec(); return q ? secAxis(q) : AXES[state.axis]; };
const planePos = () => state.t * AXES[state.axis].ext * 0.98;

const clipOn = () => state.clip && state.path == null;
function updatePlane() {
  const a = ax(), p = planePos();
  planeMesh.matrixAutoUpdate = !a.sec;
  if (a.sec) {
    planeMesh.matrix.makeBasis(new THREE.Vector3(a.w, 0, a.sec.ml*a.w), new THREE.Vector3(0, a.h, a.sec.dv*a.h), new THREE.Vector3(...a.n).negate()).setPosition(0, 0, a.zc);
    planeMesh.matrixWorldNeedsUpdate = true;
  } else {
    planeMesh.scale.set(a.w, a.h, 1);
    planeMesh.rotation.set(...a.rot);
    planeMesh.position.set(...a.at(p));
  }
  const cp = a.sec ? a.zc/a.len : p;
  clipPlane.normal.set(...a.n);
  clipPlane.constant = clipOn() ? cp : 1e3;
  planeMat.visible = state.path == null;     // a pathway needs the whole brain; only the plane's frame stays
  ghostPlane.normal.set(...a.n).negate();
  ghostPlane.constant = -cp;
  const meta = a.sec ? `${t('sec')} ${a.sec.id} · AP ${(a.sec.ap/1000).toFixed(2)} mm · ${t('sec.tilt')} ${Math.round(Math.atan(Math.hypot(a.sec.dv, a.sec.ml))*180/Math.PI)}°`
    : `${t('axis.'+state.axis)} · ${a.ccf} ${(a.toUm(p)/1000).toFixed(2)} mm`;
  planeTag();
  $('#sliceMeta').textContent = meta; $('#bigMeta').textContent = meta;
  $('#slider').value = $('#bigSlider').value = state.t;
}

/* ============================================================
   2D section: sample → composite (QuPath-style additive channels)
   ============================================================ */
// Fluorescence is sampled coarsely while the plane moves, then refined once it stops.
// Boundaries are vector paths, so they stay sharp at any size.
const LOW = 260, HIGH = 900, HIGH_OPEN = 1400, TEX_LONG = 1600;
const curCond = { ...COND[state.cond] };
let cur = null;          // { W, H, vals, young, mask }
let job = null, idleSince = 0;

function newSlice(long) {
  const a = ax(), s = long / Math.max(a.w, a.h);
  const W = Math.round(a.w*s), H = Math.round(a.h*s), n = W*H;
  return { W, H, long, row:0, a, p:planePos(), cond:{ ...curCond }, vals:new Float32Array(n*NC), young:state.diff ? new Float32Array(n*NC) : null, mask:new Uint8Array(n), est:new Uint8Array(n), sec:layer.vol ? readySec() : null };
}
const rowTmp = new Float32Array(MAXC);
function sampleRow(q) {
  const j = q.row++;
  for (let i = 0; i < q.W; i++) {
    const [x, y, z] = q.a.map((i+0.5)/q.W, (j+0.5)/q.H, q.p), k = j*q.W + i;
    if (layer.vol) { if (nearTissue(x, y, z)) { q.mask[k] = 1; sampleVol(x, y, z, rowTmp, q.sec); if (estShare > 0.5) q.est[k] = 1; q.vals.set(rowTmp.subarray(0, NC), k*NC); } continue; }
    if (sampleParts(x, y, z) < 0.02) continue;    // slightly past the tissue edge; the vector outline trims it
    q.mask[k] = 1;
    partsToCond(q.cond, rowTmp); q.vals.set(rowTmp.subarray(0, NC), k*NC);
    if (q.young) { partsToCond(COND.young, rowTmp); q.young.set(rowTmp.subarray(0, NC), k*NC); }
  }
}
function computeSlice() {
  const q = newSlice(LOW);
  while (q.row < q.H) sampleRow(q);
  cur = q; job = null; idleSince = performance.now();
}
function refine() {
  const near = layer.vol && performance.now() - idleSince > 160 ? activeSec() : null;
  if (near && !secReady(near)) loadSec(near);
  const want = layer.vol ? (readySec() ? HIGH : 520) : bigOpen() ? HIGH_OPEN : HIGH;   // the public volumes are 100-200 um, so more pixels add nothing
  if (!cur || cur.long >= want || performance.now() - idleSince < 160) return;
  if (!job || job.long !== want) job = newSlice(want);
  const end = performance.now() + 8;
  while (job.row < job.H && performance.now() < end) sampleRow(job);
  if (job.row >= job.H) { cur = job; job = null; needCompose = true; }
}

const fluorCanvas = document.createElement('canvas');   // colored pixels, before outlines
function composeFluor() {
  const { W, H, vals, young, mask, est } = cur, hp = Math.max(5, Math.round(W/75));
  fluorCanvas.width = W; fluorCanvas.height = H;
  const ctx = fluorCanvas.getContext('2d');
  const img = ctx.createImageData(W, H), d = img.data;
  const vis = CHANNELS.map((c, i) => c.on ? i : -1).filter(i => i >= 0);
  const f = state.focus, diff = state.diff && young;
  for (let k = 0; k < W*H; k++) {
    if (!mask[k]) continue;
    let r = 0.02, g = 0.022, b = 0.03;
    if (diff) {
      const dv = vals[k*NC+f] - young[k*NC+f];
      const m = Math.min(1, Math.abs(dv) / 0.25);
      const c = dv >= 0 ? [1.0, 0.55, 0.2] : [0.25, 0.75, 1.0];
      const ctxv = 0.13 * vals[k*NC];
      r += ctxv + c[0]*m; g += ctxv + c[1]*m; b += ctxv + c[2]*m;
    } else {
      let seen = !layer.vol || !vis.length;
      for (const c of vis) { const ch = CHANNELS[c], x = vals[k*NC+c]; if (x !== x) continue; seen = true; const v = Math.min(1, x*ch.gain); r += ch.color[0]*v; g += ch.color[1]*v; b += ch.color[2]*v; }
      if (!seen) r = g = b = 0.2;            // no measurement here: flat grey, never zero
      else if (est[k] && ((k % W) + Math.floor(k / W)) % hp < hp*0.3) { r *= 0.45; g *= 0.45; b *= 0.45; }   // estimates are hatched
    }
    const o = k*4;
    d[o] = Math.min(255, r*255); d[o+1] = Math.min(255, g*255); d[o+2] = Math.min(255, b*255); d[o+3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

// Vector paths for the current plane, selection and drill-down level
let vec = null;
function updateVectors() {
  const a = ax();
  const q = Math.floor(a.toUm(planePos()) / VU), id = [state.axis, a.sec?.id, q, expanded(), state.path].join();
  if (vec?.id !== id) {
    const paths = buildContours(a.cols, a.rows, (c, r) => DISP[a.lab(c, r, q)]);
    const all = paths(i => i), lines = new Path2D();
    all.forEach(p => lines.addPath(p));
    const [u0, v0] = a.uv(0, 0), [u1, v1] = a.uv(1, 1);
    vec = { id, paths, all, lines, tissue:paths(i => TIS[i+1] ? 1 : -1).get(1), u0, v0, du:u1-u0, dv:v1-v0, sel:NaN };
  }
  const selKey = `${state.sel}|${state.path}`;
  if (vec.sel !== selKey) { vec.sel = selKey; vec.dim = vec.paths(i => inSel(i) ? -1 : 1).get(1); }
}
// Draw the section into a w x h pixel box; (ox, oy, zoom) pan and magnify it
function drawSection(ctx, w, h, mode, linePx, ox = 0, oy = 0) {
  const grid = () => ctx.setTransform(vec.du*w, 0, 0, vec.dv*h, ox + vec.u0*w, oy + vec.v0*h);
  const px = 1 / Math.abs(vec.du*w);
  ctx.lineJoin = 'round';
  if (mode === 'anat') {
    grid();
    for (const [i, p] of vec.all) {
      const s = (inSel(i) ? 0.92 : 0.32)*255, c = REGIONS[i].rgb;
      ctx.fillStyle = ctx.strokeStyle = `rgb(${c.map(v => Math.round(v*s)).join()})`;
      ctx.lineWidth = px; ctx.fill(p); ctx.stroke(p);   // hairline stroke hides antialiasing seams
    }
  } else {
    if (vec.tissue) {
      ctx.save();
      grid(); ctx.clip(vec.tissue);
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(fluorCanvas, ox, oy, w, h);
      ctx.restore();
    }
    grid();
    if (vec.dim) { ctx.globalCompositeOperation = 'source-atop'; ctx.fillStyle = 'rgba(0,0,0,.72)'; ctx.fill(vec.dim); ctx.globalCompositeOperation = 'source-over'; }
  }
  if (state.outlines) {
    ctx.lineWidth = linePx*px;
    ctx.strokeStyle = mode === 'anat' ? 'rgba(0,0,0,.5)' : 'rgba(255,255,255,.62)';
    ctx.stroke(vec.lines);
  }
  ctx.setTransform(1, 0, 0, 1, 0, 0);
}
function fitCanvas(c, w, h) {
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; return true; }
  c.getContext('2d').clearRect(0, 0, w, h);
  return false;
}
function drawTex() {
  const a = ax(), s = TEX_LONG / Math.max(a.w, a.h), w = Math.round(a.w*s), h = Math.round(a.h*s);
  if (fitCanvas(texCanvas, w, h) || !planeTex) rebuildTex();
  drawSection(texCanvas.getContext('2d'), w, h, state.colorBy === 'channels' ? 'fluor' : 'anat', 2.2);
  planeTex.needsUpdate = true;
}
// Section box inside a canvas element, in CSS px
function fitBox(el) {
  const a = ax(), w = el.clientWidth, h = el.clientHeight, s = Math.min(w/a.w, h/a.h);
  return { x:(w - a.w*s)/2, y:(h - a.h*s)/2, w:a.w*s, h:a.h*s };
}
function drawPanel() {
  const dpr = Math.min(devicePixelRatio, 2), b = fitBox(sliceCanvas);
  fitCanvas(sliceCanvas, Math.round(sliceCanvas.clientWidth*dpr), Math.round(sliceCanvas.clientHeight*dpr));
  if (b.w > 0) drawSection(sliceCanvas.getContext('2d'), b.w*dpr, b.h*dpr, 'fluor', dpr, b.x*dpr, b.y*dpr);
}
function drawBig() {
  if (!bigOpen()) return;
  const dpr = Math.min(devicePixelRatio, 2), b = bigBox();
  fitCanvas(bigCanvas, Math.round(bigCanvas.clientWidth*dpr), Math.round(bigCanvas.clientHeight*dpr));
  if (b.w > 0) drawSection(bigCanvas.getContext('2d'), b.w*dpr, b.h*dpr, 'fluor', 1.3*dpr, b.x*dpr, b.y*dpr);
}
function compose() { composeFluor(); updateVectors(); drawTex(); drawPanel(); drawBig(); }
let needSlice = true, needCompose = true, needPanel = false, needBig = false;

/* ============================================================
   Region selection, coloring, info card, region list
   ============================================================ */
const DARK = new THREE.Color(0x23262d);
function regionColor(i) {
  if (state.colorBy === 'anatomy') return REGIONS[i].base.clone();
  const st = STATS[i][state.cond];
  if (state.diff) {
    const f = state.focus, dv = (st[f] - STATS[i].young[f]) / Math.max(1e-6, STAT_MAX[f] - STAT_MIN[f]);
    const m = Math.min(1, Math.abs(dv) / 0.5);
    return DARK.clone().lerp(new THREE.Color().setRGB(...(dv >= 0 ? [1.0, 0.55, 0.2] : [0.25, 0.75, 1.0]), THREE.SRGBColorSpace), m);
  }
  // additive composite of every visible channel, each scaled to its range across regions
  let r = 0.10, g = 0.11, b = 0.13;
  if (CHANNELS.every((c, ci) => !c.on || !Number.isFinite(st[ci]))) return DARK.clone();
  CHANNELS.forEach((c, ci) => {
    if (!c.on || !Number.isFinite(st[ci])) return;
    const v = clamp01((st[ci] - STAT_MIN[ci]) / Math.max(1e-6, STAT_MAX[ci] - STAT_MIN[ci]) * c.gain * 0.6);
    r += c.color[0]*v; g += c.color[1]*v; b += c.color[2]*v;
  });
  return new THREE.Color().setRGB(Math.min(1, r), Math.min(1, g), Math.min(1, b), THREE.SRGBColorSpace);
}
function updateColors() {
  REGIONS.forEach((r, i) => {
    r.targetColor = regionColor(i);
    r.targetEmissive = state.sel === i || curPath()?.set.has(i) ? r.targetColor.clone().multiplyScalar(0.22) : new THREE.Color(0);
  });
}
const camGoal = { target:new THREE.Vector3(), pos:null };
function setSel(i) {
  const had = state.sel, hadPath = state.path;
  state.path = null;
  state.sel = (i == null || i < 0) ? null : i;
  camGoal.target.copy(state.sel == null || state.sel === ROOT ? new THREE.Vector3() : REGIONS[state.sel].center);
  updateDisp(); updateColors(); renderCard(); renderRegionList(); needCompose = true;
  if (hadPath != null) { camGoal.pos = homePos(); atHome = false; showTraces(); renderPathList(); updatePlane(); }
  const tab = $('aside').dataset.tab;
  if (state.sel == null) { if (tab === 'region') setTab('channels'); }
  else if (state.sel !== had && tab !== 'regions') setTab('region');   // browsing the list keeps the list open
}
// Compact layout: the side panel becomes tabs, and the region card moves into it
function setTab(k) {
  $('aside').dataset.tab = k;
  document.querySelectorAll('#tabs button').forEach(b => b.classList.toggle('on', b.dataset.tab === k));
  $('aside').scrollTop = 0;
}
document.querySelectorAll('#tabs button').forEach(b => b.onclick = () => setTab(b.dataset.tab));
function placeCard() { $(COMPACT.matches ? 'aside' : '#stage').append($('#card')); if (step >= 0) tour(step); }
COMPACT.addEventListener('change', placeCard);
function renderCard() {
  const card = $('#card');
  $('#tabs [data-tab="region"]').disabled = state.sel == null && state.path == null;
  if (state.path != null) { renderPathCard(card); return; }
  if (state.sel == null) { card.classList.add('hidden'); return; }
  const rg = REGIONS[state.sel];
  const parentLine = rg.level === 2 ? ` · ${t('card.subOf')} ${rname(REGIONS[parentOf(state.sel)])}` : '';
  const kids = CHILDREN[state.sel].length;
  card.innerHTML = `
    <button class="x" aria-label="close">×</button>
    <div class="mono">${t('card.eyebrow')} · ${rg.acronym} · Allen ID ${rg.id}${parentLine}</div>
    <h3>${rname(rg)}</h3>
    <p class="desc">${rdesc(rg)}</p>
    <div class="facts mono"><span>${t('card.volume')} ${rg.volume_mm3 < 1 ? rg.volume_mm3.toFixed(2) : rg.volume_mm3.toFixed(1)} mm³</span>${kids ? `<span>${kids} ${t('card.subCount')}</span>` : ''}</div>
    ${layer.vol ? volRows(STATS[state.sel].young) : `<div class="legend mono">${COND_KEYS.map(k => `<span><i></i>${t('cond.'+k)}</span>`).join('')}</div>`}
    ${layer.vol ? '' : CHANNELS.map((c, ci) => {
      const v = COND_KEYS.map(k => STATS[state.sel][k][ci]);
      const dv = (v[1]-v[0]) / Math.max(1e-6, v[0]) * 100;
      return `<div class="statrow ${ci === state.focus ? 'f' : ''}" data-ci="${ci}">
        <div><div class="cn"><i style="background:${hex(c)}"></i>${c.name}</div>
        <div class="mono">${t('card.agedVsYoung')} ${dv >= 0 ? '+' : ''}${dv.toFixed(0)}%</div></div>
        <div class="bars">${v.map((x, k) => `<div class="b ${COND_KEYS[k] === state.cond ? 'cur' : ''}" style="width:${Math.min(100, x/STAT_MAX[ci]*100)}%;--c:${hex(c)}"></div>`).join('')}</div>
      </div>`;
    }).join('')}
    <p class="foot mono">${footOf(state.sel)}</p>`;
  card.classList.remove('hidden');
  card.querySelector('.x').onclick = () => setSel(null);
  card.querySelectorAll('.statrow').forEach(el => el.onclick = () => setFocus(+el.dataset.ci));
}
// One bar per channel, most enriched first, against the whole-brain mean
const vsBrain = (v, c) => (v / STATS[ROOT].young[c] - 1) * 100;
function volRows(v) {
  const k = c => Number.isFinite(v[c]) ? vsBrain(v[c], c) : -1e9;
  return CHANNELS.map((c, ci) => ci).sort((a, b) => k(b) - k(a)).map(ci => {
    const c = CHANNELS[ci], ok = Number.isFinite(v[ci]);
    return `<div class="statrow ${ci === state.focus ? 'f' : ''}" data-ci="${ci}"><div><div class="cn"><i style="background:${hex(c)}"></i>${c.name}</div>
      <div class="mono">${ok ? `${t('card.vsBrain')} ${pct(vsBrain(v[ci], ci))}` : t('noData')}</div></div>
      <div class="bars">${ok ? `<div class="b cur" style="width:${Math.min(100, v[ci]/STAT_MAX[ci]*100)}%;--c:${hex(c)}"></div>` : ''}</div></div>`;
  }).join('');
}
function footOf(i) {
  if (!layer.vol) return t('card.foot');
  const c = CHANNELS[state.focus];
  return t('card.foot.' + layer.key).replace('{n}', i == null ? layer.mice : c.n?.[i] ?? 0) + (c.exp ? ` ${c.name}: ${expLink(c)}` : '');
}
const chip = (i, extra = '') =>
  `<button class="rchip ${state.sel === i ? 'on' : ''} ${extra}" data-i="${i}"><i style="background:#${REGIONS[i].base.getHexString()}"></i>${rname(REGIONS[i])}</button>`;
function renderRegionList() {
  const ex = expanded();
  let html = `<div class="regions">${REGIONS.filter(r => r.level < 2).map(r => chip(r.i, r.i === ex && state.sel !== ex ? 'open' : '')).join('')}</div>`;
  if (ex >= 0 && CHILDREN[ex].length) {
    html += `<div class="subhead"><span class="mono">${t('regions.sub')} ${rname(REGIONS[ex])}</span>
      <button class="linkbtn mono" id="subBack">← ${t('regions.back')}</button></div>
      <div class="regions sub">${CHILDREN[ex].map(i => chip(i)).join('')}</div>`;
  }
  $('#regionList').innerHTML = html;
  document.querySelectorAll('#regionList .rchip').forEach(b => b.onclick = () => {
    const i = +b.dataset.i;
    setSel(state.sel === i ? (REGIONS[i].level === 2 ? parentOf(i) : null) : i);
  });
  $('#subBack')?.addEventListener('click', () => setSel(null));
}

/* ============================================================
   Pathways: traced projections from the Allen Mouse Brain Connectivity Atlas
   ============================================================ */
const pname = p => t(`pw.${p.key}.name`), acr = i => RM[i].acronym;
const traceMat = new THREE.ShaderMaterial({
  uniforms:{ uColor:{ value:new THREE.Color() }, uTime:{ value:0 }, uIn:{ value:0 }, uPick:{ value:-1 } },
  transparent:true, depthWrite:false,
  vertexShader:`attribute float along; attribute float phase; attribute float line; varying float vA; varying float vP; varying float vL; varying vec3 vN; varying vec3 vV;
    void main() { vA = along; vP = phase; vL = line; vec4 mv = modelViewMatrix * vec4(position, 1.0); vN = normalize(normalMatrix * normal); vV = normalize(-mv.xyz); gl_Position = projectionMatrix * mv; }`,
  fragmentShader:`uniform vec3 uColor; uniform float uTime, uIn, uPick; varying float vA, vP, vL; varying vec3 vN, vV;
    void main() {
      if (vA > uIn) discard;                                            // traces grow from source to target
      float d = fract(vA - uTime*0.22 - vP), pulse = smoothstep(0.86, 1.0, d);   // a spark travelling towards the target
      float facing = 0.6 + 0.4*abs(dot(vN, vV));
      float own = (uPick < 0.0) ? 1.0 : (abs(vL - uPick) < 0.5 ? 1.6 : 0.35);
      vec3 c = mix(uColor * facing, vec3(1.0), pulse*0.7);
      gl_FragColor = vec4(c, min(1.0, (0.62 + 0.38*pulse) * own));
      #include <colorspace_fragment>
    }`,
});
let traces = null, traceLabels = [];
function traceGeometry(p) {
  const SIDES = 5, pos = [], nor = [], along = [], phase = [], line = [], idx = [];
  p.lines.forEach((L, li) => {
    const pts = [];
    for (let k = 0; k < L.xyz.length; k += 3) pts.push(new THREE.Vector3((MLc-L.xyz[k+2])*S, (DVc-L.xyz[k+1])*S, (APc-L.xyz[k])*S));
    const curve = new THREE.CatmullRomCurve3(pts, false, 'centripetal'), n = Math.max(16, pts.length*2);
    const fr = curve.computeFrenetFrames(n, false), ph = hash01(p.key + li), v = new THREE.Vector3(), base = pos.length/3;
    for (let i = 0; i <= n; i++) {
      const c = curve.getPointAt(i/n), rad = 0.0075 * (0.45 + 0.55*Math.sin(Math.PI*Math.min(1, 0.15 + i/n)));
      for (let s = 0; s < SIDES; s++) {
        const a = s/SIDES*Math.PI*2;
        v.copy(fr.normals[i]).multiplyScalar(Math.cos(a)).addScaledVector(fr.binormals[i], Math.sin(a));
        pos.push(c.x + v.x*rad, c.y + v.y*rad, c.z + v.z*rad); nor.push(v.x, v.y, v.z); along.push(i/n); phase.push(ph); line.push(li);
        if (i < n) { const a0 = base + i*SIDES + s, a1 = base + i*SIDES + (s+1)%SIDES; idx.push(a0, a1, a0+SIDES, a1, a1+SIDES, a0+SIDES); }
      }
    }
  });
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
  for (const [k, a] of [['along', along], ['phase', phase], ['line', line]]) g.setAttribute(k, new THREE.Float32BufferAttribute(a, 1));
  g.setIndex(idx);
  return g;
}
function addLabel(text, cls, at, color) {
  const el = document.createElement('div');
  el.textContent = text; el.className = cls; el.style.setProperty('--c', color);
  $('#labels').append(el); traceLabels.push({ el, at, cls });
}
// Where the traces end (targets) or start (sources): labels sit there, not at the two-sided region centre
function endPoint(p, i, isSrc) {
  const v = new THREE.Vector3(), q = new THREE.Vector3(); let n = 0;
  for (const L of p.lines) if (L[isSrc ? 's' : 't'] === i) { const k = isSrc ? 0 : L.xyz.length-3; v.add(q.set((MLc-L.xyz[k+2])*S, (DVc-L.xyz[k+1])*S, (APc-L.xyz[k])*S)); n++; }
  return n ? v.divideScalar(n) : REGIONS[i].center.clone();
}
function showTraces() {
  if (traces) { scene.remove(traces); traces.geometry.dispose(); traces = null; }
  labelTraces();
  const p = curPath(); if (!p) return;
  traces = new THREE.Mesh(traceGeometry(p), traceMat); traces.renderOrder = 5; scene.add(traces);
  traceMat.uniforms.uColor.value.set(p.color); traceMat.uniforms.uIn.value = 0; traceMat.uniforms.uPick.value = -1;
}
function labelTraces() {
  traceLabels = []; $('#labels').innerHTML = '';
  const p = curPath(); if (!p) return;
  for (const i of new Set(p.src)) addLabel(acr(i), 'src mono', endPoint(p, i, true), p.color);
  for (const i of new Set(p.links.map(l => l.t))) if (!p.src.includes(i) || p.contra) addLabel(acr(i), 'mono', endPoint(p, i, false), p.color);
  const box = new THREE.Box3();
  traceLabels.forEach(l => box.expandByPoint(l.at));
  const top = box.getCenter(new THREE.Vector3()); top.y = box.max.y;
  addLabel(pname(p), 'pname', top, p.color);
}
const proj = new THREE.Vector3();
// On wide screens the pathway card covers the left of the stage, so the view slides right to clear it
let shift = 0;
function slideView() {
  const want = state.path != null && !COMPACT.matches ? $('#card').offsetWidth + 18 : 0;
  if (Math.abs(want - shift) < 0.5 && shift === want) return;
  shift = Math.abs(want - shift) < 0.5 ? want : shift + (want - shift)*0.12;
  applyShift();
}
function applyShift() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (shift) camera.setViewOffset(w, h, -shift/2, 0, w, h); else camera.clearViewOffset();
}
function placeLabels() {
  const w = canvas.clientWidth, h = canvas.clientHeight, left = shift + 4, done = [];
  let mx = 0, my = 0, n = 0;                   // region labels move outward from the middle of the bundle
  for (const l of traceLabels) { l.p = proj.copy(l.at).project(camera).clone(); if (!/pname|trace/.test(l.cls)) { mx += l.p.x; my += l.p.y; n++; } }
  mx = (mx/n*0.5+0.5)*w; my = (0.5-my/n*0.5)*h;
  for (const l of traceLabels) {
    const { el, cls } = l;
    proj.copy(l.p);
    const ew = el.offsetWidth, eh = el.offsetHeight;
    let px = (proj.x*0.5+0.5)*w, py = (0.5-proj.y*0.5)*h;
    if (cls === 'trace') py += 24;
    else if (cls === 'pname') { if (COMPACT.matches) { px = w/2; py = h - eh/2 - 2; } else py -= 70; }
    else { const dx = px - mx, dy = py - my, d = Math.hypot(dx, dy) || 1, o = COMPACT.matches ? 26 : 42; px += dx/d*(o + ew/2); py += (d > 1 ? dy/d : -1)*o; }
    const x = Math.max(left, Math.min(w - ew - 4, px - ew/2));
    let y = Math.max(4, Math.min(h - eh - 4, py - eh/2));
    for (let k = 0; k < 6; k++) {              // step aside for labels already placed
      const o = done.find(o => x < o.x + o.w + 2 && o.x < x + ew + 2 && y < o.y + o.h + 2 && o.y < y + eh + 2);
      if (!o) break;
      y = cls === 'pname' && !COMPACT.matches ? o.y - eh - 3 : o.y + o.h + 3;
    }
    done.push({ x, y, w:ew, h:eh });
    el.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px)`;
  }
}
// Click one trace: which experiment it comes from
function pickTrace(ev) {
  if (!traces) return false;
  const h = traces && ray.intersectObject(traces, false)[0]; if (!h) return false;
  const p = curPath(), li = traces.geometry.getAttribute('line').getX(h.face.a), L = p.lines[li];
  traceMat.uniforms.uPick.value = li;
  traceLabels.filter(l => l.cls === 'trace').forEach(l => l.el.remove());
  traceLabels = traceLabels.filter(l => l.cls !== 'trace');
  addLabel(`${acr(L.s)} → ${acr(L.t)} · Allen #${L.e}`, 'trace mono', h.point.clone(), p.color);
  return true;
}
function setPath(k) {
  const same = state.path === k;
  setSel(null);
  if (same) return;
  state.path = k;
  updateDisp(); updateColors(); updatePlane(); showTraces(); renderCard(); framePath(); renderRegionList(); renderPathList(); needCompose = true;
  if ($('aside').dataset.tab !== 'pathways') setTab('region');
}
// Turn to the traced (right) hemisphere and frame the traces
function framePath() {
  traces.geometry.computeBoundingSphere();
  const { center, radius } = traces.geometry.boundingSphere;
  const card = COMPACT.matches ? 0 : $('#card').offsetWidth + 18, fit = Math.min(1, (canvas.clientWidth - card) / canvas.clientHeight);
  const dist = Math.max(3.4, Math.min(10, 1.35*Math.max(radius, 0.75) / Math.sin(THREE.MathUtils.degToRad(16)) / fit));
  camGoal.target.copy(center);
  camGoal.pos = new THREE.Vector3(-4.4, 2.6, 4.0).normalize().multiplyScalar(dist).add(center);
  atHome = false;
}
function renderPathList() {
  $('#pathList').innerHTML = PW.pathways.map(p => `<button class="rchip ${state.path === p.key ? 'on' : ''}" data-p="${p.key}"><i style="background:${p.color}"></i>${pname(p)}</button>`).join('');
  document.querySelectorAll('#pathList .rchip').forEach(b => b.onclick = () => setPath(b.dataset.p));
}
// Volume-weighted mean of the pathway's regions, per condition and channel
function pathStats(p) {
  const ids = [...p.set], vol = ids.reduce((a, i) => a + RM[i].volume_mm3, 0);
  if (layer.vol) {                             // only regions that were measured count
    const v = CHANNELS.map((_, c) => {
      const q = ids.filter(i => Number.isFinite(STATS[i].young[c]));
      return q.reduce((a, i) => a + STATS[i].young[c]*RM[i].volume_mm3, 0) / q.reduce((a, i) => a + RM[i].volume_mm3, 0);
    });
    return { young:v, aged:v, treated:v };
  }
  return Object.fromEntries(COND_KEYS.map(k => [k, CHANNELS.map((_, c) => ids.reduce((a, i) => a + STATS[i][k][c]*RM[i].volume_mm3, 0) / vol)]));
}
const pct = v => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(0)}%`;
function pathInsights(p, st) {
  if (layer.vol) {
    const o = CHANNELS.map((_, c) => c).filter(c => Number.isFinite(st.young[c])).sort((a, b) => vsBrain(st.young[b], b) - vsBrain(st.young[a], a));
    if (!o.length) return [t('noData')];
    const a = o[0], z = o[o.length-1], hi = [...p.set].filter(i => Number.isFinite(STATS[i].young[a])).sort((x, y) => STATS[y].young[a] - STATS[x].young[a])[0];
    const put = (k, m) => t(k).replace(/\{(\w+)\}/g, (_, x) => m[x]);
    return [put('pw.vol1', { g:CHANNELS[a].name, d:pct(vsBrain(st.young[a], a)) }), put('pw.vol2', { g:CHANNELS[z].name, d:pct(vsBrain(st.young[z], z)) }), put('pw.ins2', { g:CHANNELS[a].name, r:rname(RM[hi]) })];
  }
  const gl = CHANNELS.map((c, i) => c.kind === 'glycan' ? i : -1).filter(i => i >= 0), ids = [...p.set];
  const rel = c => (st[state.cond][c] / Math.max(1e-6, STATS[ROOT][state.cond][c]) - 1) * 100;
  const top = gl.slice().sort((a, b) => Math.abs(rel(b)) - Math.abs(rel(a)))[0];
  let best = null;
  for (const i of ids) for (const c of gl) { const y = STATS[i].young[c], d = (STATS[i].aged[c] - y) / Math.max(1e-6, y) * 100; if (!best || Math.abs(d) > Math.abs(best.d)) best = { i, c, d }; }
  const hi = ids.slice().sort((a, b) => STATS[b][state.cond][top] - STATS[a][state.cond][top])[0];
  const fill = (k, o) => t(k).replace(/\{(\w+)\}/g, (_, x) => o[x]);
  const out = [fill('pw.ins1', { g:CHANNELS[top].name, d:pct(rel(top)), c:t('cond.'+state.cond) }), fill('pw.ins2', { g:CHANNELS[top].name, r:rname(RM[hi]) }),
               fill('pw.ins3', { g:CHANNELS[best.c].name, r:rname(RM[best.i]), d:pct(best.d) })];
  const s = STATS[best.i], moved = s.aged[best.c] - s.young[best.c], back = (s.aged[best.c] - s.treated[best.c]) / moved * 100;
  if (Math.abs(moved) > 0.01) out.push(fill('pw.ins4', { d:Math.round(back) + '%' }));
  return out;
}
function renderPathCard(card) {
  const on = CHANNELS.map((c, i) => c.on ? i : -1).filter(i => i >= 0);
  const cols = !layer.vol ? CHANNELS.map((_, i) => i) : on.length ? on.slice(0, 6) : [state.focus];
  const p = curPath(), st = pathStats(p), mx = Math.max(...p.links.map(l => l.density));
  const scroll = card.scrollTop;
  card.innerHTML = `
    <button class="x" aria-label="close">×</button>
    <div class="mono">${t('pathway')} · ${p.nExp} ${t('pw.exps')}</div>
    <h3>${pname(p)}</h3>
    <p class="desc">${t(`pw.${p.key}.desc`)}</p>
    <h4>${t('pw.route')}</h4>
    ${p.links.map(l => `<div class="route" style="--c:${p.color}" title="${rname(RM[l.s])} → ${rname(RM[l.t])} (${l.n})"><span>${acr(l.s)} → ${acr(l.t)}</span><div class="bar"><i style="width:${Math.max(2, l.density/mx*100)}%"></i></div><span class="mono">${l.density.toFixed(3)}</span></div>`).join('')}
    <h4>${t(layer.vol ? 'pw.sig.' + layer.key : 'pw.sig')}</h4>
    <ul class="ins">${pathInsights(p, st).map(x => `<li>${x}</li>`).join('')}</ul>
    ${layer.vol ? volRows(st.young) : `<div class="legend mono" style="margin-top:10px">${COND_KEYS.map(k => `<span><i></i>${t('cond.'+k)}</span>`).join('')}</div>`}
    ${layer.vol ? '' : CHANNELS.map((c, ci) => {
      const v = COND_KEYS.map(k => st[k][ci]), dv = (v[1]-v[0]) / Math.max(1e-6, v[0]) * 100;
      return `<div class="statrow ${ci === state.focus ? 'f' : ''}" data-ci="${ci}">
        <div><div class="cn"><i style="background:${hex(c)}"></i>${c.name}</div><div class="mono">${t('card.agedVsYoung')} ${pct(dv)}</div></div>
        <div class="bars">${v.map((x, k) => `<div class="b ${COND_KEYS[k] === state.cond ? 'cur' : ''}" style="width:${Math.min(100, x/STAT_MAX[ci]*100)}%;--c:${hex(c)}"></div>`).join('')}</div></div>`;
    }).join('')}
    <h4>${layer.vol ? t('pw.byRegion.vol') : `${t('pw.byRegion')} · ${t('cond.'+state.cond)}${state.diff ? ' ' + t('diff') : ''}`}</h4>
    <table class="heat"><tr><th></th>${cols.map(ci => CHANNELS[ci]).map(c => `<th title="${c.name}"><i style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${hex(c)}"></i></th>`).join('')}</tr>
    ${[...p.set].map(i => `<tr><th title="${rname(RM[i])}">${acr(i)}</th>${cols.map(ci => {
      const c = CHANNELS[ci];
      if (!Number.isFinite(STATS[i].young[ci])) return `<td title="${t('noData')}">–</td>`;
      const v = STATS[i][state.cond][ci], d = v - STATS[i].young[ci], f = state.diff ? Math.min(1, Math.abs(d)/0.3) : clamp01(v/STAT_MAX[ci]);
      const col = state.diff ? (d >= 0 ? '#ff8c33' : '#40bfff') : hex(c);
      return `<td style="background:color-mix(in srgb, ${col} ${Math.round(8 + f*72)}%, var(--panel-2))" title="${rname(RM[i])} · ${c.name}">${state.diff ? d.toFixed(2) : layer.vol ? pct(vsBrain(v, ci)) : v.toFixed(2)}</td>`;
    }).join('')}</tr>`).join('')}</table>
    <p class="foot mono">${t(layer.vol ? 'pw.foot.vol' : 'pw.foot')}${p.cre ? ' ' + t('pw.cre') : ''}${layer.vol ? ' ' + footOf(null) : ''} Oh et al., Nature 2014 · <a href="https://connectivity.brain-map.org" target="_blank" rel="noopener">connectivity.brain-map.org ↗</a></p>`;
  card.classList.remove('hidden'); card.scrollTop = scroll;
  card.querySelector('.x').onclick = () => setSel(null);
  card.querySelectorAll('.statrow').forEach(el => el.onclick = () => setFocus(+el.dataset.ci));
}

/* ============================================================
   Channels panel
   ============================================================ */
function renderChannels() {
  $('#chanList').innerHTML = CHANNELS.map((c, i) => `
    <div class="chan ${i === state.focus ? 'focus' : ''}" data-i="${i}">
      <button class="sw ${c.on ? 'on' : ''}" style="--c:${hex(c)}" data-tip="tip.toggle" aria-label="toggle ${c.name}"></button>
      <div class="cname"><span>${c.name}</span><span class="tag">${tagOf(c)}</span></div>
      <input type="range" min="0.4" max="3" step="0.01" value="${c.gain}" data-tip="tip.gain" aria-label="gain ${c.name}">
    </div>`).join('');
  document.querySelectorAll('.chan').forEach(row => {
    const i = +row.dataset.i;
    row.onclick = () => setFocus(i);
    row.querySelector('.sw').onclick = e => { e.stopPropagation(); const c = CHANNELS[i]; c.on = !c.on; e.currentTarget.classList.toggle('on'); wantVol(i); if (layer.vol) refreshPlane(); updateColors(); if (state.path != null) renderCard(); needCompose = true; };
    const sl = row.querySelector('input');
    sl.onclick = e => e.stopPropagation();
    sl.oninput = () => { CHANNELS[i].gain = +sl.value; updateColors(); needCompose = true; };
  });
}
// a measured channel's volume is fetched the first time it is shown
function wantVol(i) {
  const c = CHANNELS[i], L = layer;
  if (!L.vol || volOf(c)) return;
  $('#layerMsg').textContent = t('layer.loading');
  loadVol(c).then(() => { $('#layerMsg').textContent = ''; if (layer === L) { job = null; needSlice = true; } },
    e => { console.error(e); $('#layerMsg').textContent = t('layer.fail'); });
}
document.querySelectorAll('[data-layer]').forEach(b => b.onclick = () => setLayer(b.dataset.layer));
function setFocus(i) {
  state.focus = i;
  document.querySelectorAll('.chan').forEach(r => r.classList.toggle('focus', +r.dataset.i === i));
  if (layer.vol) { wantVol(i); renderBrain(); }
  renderCard(); updateColors(); needCompose = true;
}
function renderColorBy() {
  const opts = $('#colorBy').options;
  opts[0].textContent = t('colorBy.anatomy');
  opts[1].textContent = t('colorBy.channels');
}

/* ============================================================
   UI wiring
   ============================================================ */
function setCond(k) {
  state.cond = k;
  document.querySelectorAll('[data-cond]').forEach(b => b.classList.toggle('on', b.dataset.cond === k));
  updateColors(); renderCard();
}
document.querySelectorAll('[data-cond]').forEach(b => b.onclick = () => setCond(b.dataset.cond));
document.querySelectorAll('[data-axis]').forEach(b => b.onclick = () => {
  state.axis = b.dataset.axis;
  document.querySelectorAll('[data-axis]').forEach(x => x.classList.toggle('on', x === b));
  updatePlane(); needSlice = true;
});
$('#slider').oninput = e => { state.t = +e.target.value; updatePlane(); needSlice = true; };
$('#clip').onchange = e => { state.clip = e.target.checked; updatePlane(); };
$('#diff').onchange = e => { state.diff = e.target.checked; if (curPath()) renderCard(); needSlice = true; updateColors(); };
$('#outlines').onchange = e => { state.outlines = e.target.checked; needCompose = true; };
$('#colorBy').onchange = e => { state.colorBy = e.target.value; updateColors(); needCompose = true; };
$('#reset').onclick = () => { camGoal.pos = homePos(); atHome = true; setSel(null); };
$('#theme').onclick = () => applyTheme(state.theme === 'dark' ? 'light' : 'dark');
$('#lang').onchange = e => { state.lang = e.target.value; localStorage.setItem('gba.lang', state.lang); applyI18n(); };
$('#help').onclick = () => { setView('atlas'); tour(0); };
addEventListener('keydown', e => {
  if (state.view !== 'atlas' || (e.target.matches('input, select, textarea') && !(bigOpen() && e.key === 'Escape'))) return;
  if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
    state.t = Math.max(-1, Math.min(1, state.t + (e.key === 'ArrowRight' ? 0.02 : -0.02)));
    updatePlane(); needSlice = true;
  }
  if (e.key === 'Escape') { if (bigOpen()) closeBig(); else if (step >= 0) tour(-1); else setSel(null); }
});

// Atlas / About views (hash routed so the About page has its own link)
function setView(v, push = true) {
  state.view = v;
  document.body.dataset.view = v;
  document.querySelectorAll('a[data-view], button[data-view]').forEach(b => b.classList.toggle('on', b.dataset.view === v));
  if (push) history.replaceState(null, '', v === 'about' ? '#about' : location.pathname);
  if (v === 'about') { closeBig(); tour(-1); $('#about').scrollTop = 0; } else resize();
}
document.querySelectorAll('a[data-view], button[data-view]').forEach(b => b.onclick = e => { e.preventDefault(); setView(b.dataset.view); });
$('#toData').onclick = e => { e.preventDefault(); setView('about'); $('#dataCredits').scrollIntoView(); };
addEventListener('hashchange', () => setView(location.hash === '#about' ? 'about' : 'atlas', false));

function applyTheme(th) {
  state.theme = th; localStorage.setItem('gba.theme', th);
  document.documentElement.dataset.theme = th;
  const cs = getComputedStyle(document.documentElement);
  scene.background = new THREE.Color(cs.getPropertyValue('--scene').trim());
  frame.material.color.set(cs.getPropertyValue('--accent').trim());
}
function applyI18n() {
  document.documentElement.lang = state.lang === 'zh' ? 'zh-CN' : state.lang;
  $('#lang').value = state.lang;
  document.querySelectorAll('[data-i18n]').forEach(el => el.textContent = t(el.dataset.i18n));
  renderLayer(); renderChannels(); renderColorBy(); renderCard(); renderRegionList(); renderPathList(); labelTraces(); updatePlane();
  leaveSection();
  if (step >= 0) tour(step);
}

/* 3D picking + hover */
const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
// a click on something already selected drills into the subregion under the cursor
const drill = (disp, finest) => disp === state.sel && finest >= 0 && RM[finest].level === 2 && parentOf(finest) === disp ? finest : disp;
function pick(ev, forClick = false) {
  const r = canvas.getBoundingClientRect();
  ndc.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(ndc, camera);
  const P = curPath();
  const pickables = [...(P ? [] : [planeMesh]), ...REGIONS.filter(rg => rg.mesh.visible && (P ? P.set.has(rg.i) : isShown(rg.i))).map(rg => rg.mesh)];
  const hits = ray.intersectObjects(pickables, false)
    .filter(h => h.object === planeMesh || !clipOn() || clipPlane.distanceToPoint(h.point) >= -1e-4);
  for (const h of hits) {
    if (h.object === planeMesh) {
      const g = regionAt(h.point.x, h.point.y, h.point.z);
      if (g) return forClick ? drill(DISP[g], g - 1) : DISP[g];
      continue;
    }
    if (h.object !== REGIONS[ROOT].mesh) return REGIONS.findIndex(rg => rg.mesh === h.object);
  }
  return hits.some(h => h.object === REGIONS[ROOT].mesh) ? ROOT : null;
}
let down = null;
const fingers = new Set();                  // a second finger means pinch, never a tap
const slop = e => e.pointerType === 'touch' ? 12 : 5;
canvas.addEventListener('pointerdown', e => {
  if (e.isPrimary) fingers.clear();
  fingers.add(e.pointerId); down = fingers.size === 1 ? [e.clientX, e.clientY] : null;
});
canvas.addEventListener('pointerup', e => {
  fingers.delete(e.pointerId);
  if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < slop(e)) {
    const hit = pick(e, true);               // also aims the ray for pickTrace
    if (!pickTrace(e)) setSel(hit);
  }
  down = null;
});
canvas.addEventListener('pointercancel', e => { fingers.delete(e.pointerId); down = null; });
const hovertag = $('#hovertag');
let hoverQueued = null;
canvas.addEventListener('pointermove', e => { if (e.pointerType !== 'touch') hoverQueued = e; });
function doHover() {
  const e = hoverQueued; hoverQueued = null;
  if (e.buttons) { hovertag.style.opacity = 0; return; }
  const i = pick(e), sr = $('#stage').getBoundingClientRect();
  canvas.style.cursor = i == null ? 'grab' : 'pointer';
  if (i == null) { hovertag.style.opacity = 0; return; }
  hovertag.textContent = `${rname(REGIONS[i])} · ${REGIONS[i].acronym}`;
  hovertag.style.left = (e.clientX - sr.left) + 'px'; hovertag.style.top = (e.clientY - sr.top) + 'px';
  hovertag.style.opacity = 1;
}
canvas.addEventListener('pointerleave', () => { hoverQueued = null; hovertag.style.opacity = 0; });

/* 2D section: small panel and enlarged view (hover readout, zoom, pan, select) */
const bigCanvas = $('#big2d'), bigEl = $('#big');
const view = { z:1, x:0, y:0 };             // zoom and pan, CSS px
function bigOpen() { return bigEl.classList.contains('open'); }
function bigBox() {
  const b = fitBox(bigCanvas), cx = bigCanvas.clientWidth/2, cy = bigCanvas.clientHeight/2;
  return { x:cx + (b.x-cx)*view.z + view.x, y:cy + (b.y-cy)*view.z + view.y, w:b.w*view.z, h:b.h*view.z };
}
function openBig() {
  bigEl.classList.add('open'); resetZoom(); $('#bigClose').focus(); tipEl.style.opacity = 0;
  needCompose = true;
}
function closeBig() { if (!bigOpen()) return; bigEl.classList.remove('open'); leaveSection(); sliceCanvas.focus(); }
function resetZoom() { view.z = 1; view.x = view.y = 0; zoomed(); }
function zoomed() {
  const b = fitBox(bigCanvas), mx = b.w*view.z/2, my = b.h*view.z/2;   // keep part of the section in view
  view.x = Math.max(-mx, Math.min(mx, view.x)); view.y = Math.max(-my, Math.min(my, view.y));
  $('#bigZoom').textContent = Math.round(view.z*100) + '%'; needBig = true;
}
function zoomAt(f, cx, cy) {
  const z = Math.max(1, Math.min(12, view.z*f)), k = z/view.z;
  const ox = cx - bigCanvas.clientWidth/2, oy = cy - bigCanvas.clientHeight/2;
  view.x = ox - (ox - view.x)*k; view.y = oy - (oy - view.y)*k; view.z = z;
  if (z === 1) view.x = view.y = 0;
  zoomed();
}
const pointAt = (el, box, e) => {
  const r = el.getBoundingClientRect(), u = (e.clientX - r.left - box.x)/box.w, v = (e.clientY - r.top - box.y)/box.h;
  if (u < 0 || v < 0 || u > 1 || v > 1) return null;
  const pt = ax().map(u, v, planePos()), L = regionAt(...pt);
  return L ? { pt, L } : null;
};
const hv = new Float32Array(MAXC), hy = new Float32Array(MAXC);
function hoverSection(hit) {
  if (!hit) return leaveSection();
  marker.position.set(...hit.pt); marker.visible = true;
  const [ap, dv, ml] = toCCF(...hit.pt).map(v => (v/1000).toFixed(2));
  const r = REGIONS[hit.L-1], tissue = sample(...hit.pt, curCond, hv) >= 0.5;
  if (tissue && state.diff) sample(...hit.pt, COND.young, hy);
  const chans = !tissue ? [] : state.diff
    ? [`Δ ${CHANNELS[state.focus].name.split(' ')[0]} ${(hv[state.focus] - hy[state.focus]).toFixed(2)}`]
    : CHANNELS.map((c, ci) => c.on ? `${layer.vol ? c.name : c.name.split(' ')[0]} ${realVal(c, hv[ci])}` : null).filter(Boolean);
  if (tissue && layer.vol) chans.push(readySec() ? t('tag.real') : estShare > 0.5 ? t('est') : t('meas'));
  const rest = [`${ap}/${dv}/${ml}`, ...chans].join(' · ');
  $('#readout').textContent = `${r.acronym} · ${rest}`;
  $('#bigReadout').textContent = `${rname(r)} (${r.acronym}) · ${rest}`;
}
function leaveSection() { marker.visible = false; $('#readout').textContent = t('readout.idle'); $('#bigReadout').textContent = TOUCH ? '' : t('readout.idle'); }
sliceCanvas.addEventListener('pointermove', e => hoverSection(pointAt(sliceCanvas, fitBox(sliceCanvas), e)));
sliceCanvas.addEventListener('pointerleave', leaveSection);
sliceCanvas.addEventListener('click', openBig);
sliceCanvas.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openBig(); } });
$('#expand').onclick = openBig;
$('#bigClose').onclick = closeBig;
bigEl.addEventListener('click', e => { if (e.target === bigEl) closeBig(); });
$('#bigIn').onclick = () => zoomAt(1.5, bigCanvas.clientWidth/2, bigCanvas.clientHeight/2);
$('#bigOut').onclick = () => zoomAt(1/1.5, bigCanvas.clientWidth/2, bigCanvas.clientHeight/2);
$('#bigZoom').onclick = resetZoom;
$('#bigSlider').oninput = e => { state.t = +e.target.value; updatePlane(); needSlice = true; };
bigCanvas.addEventListener('wheel', e => {
  e.preventDefault();
  const r = bigCanvas.getBoundingClientRect();
  zoomAt(Math.exp(-e.deltaY*0.0015), e.clientX - r.left, e.clientY - r.top);
}, { passive:false });
let drag = null, pinch = null;
const touches = new Map();                  // pointerId -> [x, y]
const startDrag = (x, y, moved) => { drag = { x, y, vx:view.x, vy:view.y, moved }; };
function pinchState() {
  const [p, q] = [...touches.values()], r = bigCanvas.getBoundingClientRect();
  return { d:Math.max(1, Math.hypot(p[0]-q[0], p[1]-q[1])), x:(p[0]+q[0])/2 - r.left, y:(p[1]+q[1])/2 - r.top };
}
bigCanvas.addEventListener('pointerdown', e => {
  if (e.isPrimary) touches.clear();
  touches.set(e.pointerId, [e.clientX, e.clientY]); bigCanvas.setPointerCapture(e.pointerId);
  if (touches.size === 2) { drag = null; pinch = pinchState(); }
  else if (touches.size === 1) { pinch = null; startDrag(e.clientX, e.clientY, false); }
});
bigCanvas.addEventListener('pointermove', e => {
  if (touches.has(e.pointerId)) touches.set(e.pointerId, [e.clientX, e.clientY]);
  if (pinch && touches.size === 2) {
    const n = pinchState();
    view.x += n.x - pinch.x; view.y += n.y - pinch.y;
    zoomAt(n.d / pinch.d, n.x, n.y); pinch = n;
  } else if (drag) {
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (drag.moved || Math.hypot(dx, dy) > (e.pointerType === 'touch' ? 10 : 4)) { drag.moved = true; view.x = drag.vx + dx; view.y = drag.vy + dy; zoomed(); }
  } else if (e.pointerType !== 'touch') hoverSection(pointAt(bigCanvas, bigBox(), e));
});
function endTouch(e) {
  touches.delete(e.pointerId); drag = null;
  if (pinch && touches.size === 1) startDrag(...[...touches.values()][0], true);   // carry on panning with the other finger
  if (touches.size < 2) pinch = null;
}
bigCanvas.addEventListener('pointerup', e => {
  if (drag && !drag.moved) {
    const h = pointAt(bigCanvas, bigBox(), e);
    setSel(h ? drill(DISP[h.L], h.L - 1) : null);
    if (e.pointerType === 'touch') hoverSection(h);
  }
  endTouch(e);
});
bigCanvas.addEventListener('pointercancel', endTouch);
bigCanvas.addEventListener('pointerleave', e => { if (e.pointerType !== 'touch') leaveSection(); });
new ResizeObserver(() => { needPanel = true; }).observe(sliceCanvas);
new ResizeObserver(() => { needBig = true; }).observe(bigCanvas);

/* Tooltips */
const tipEl = $('#tip'); let tipTimer;
document.addEventListener('pointerover', e => {
  if (e.pointerType === 'touch') return;
  const el = e.target.closest('[data-tip]'); if (!el) return;
  clearTimeout(tipTimer);
  tipTimer = setTimeout(() => {
    tipEl.textContent = t(el.dataset.tip);
    const r = el.getBoundingClientRect(), tw = tipEl.offsetWidth, th = tipEl.offsetHeight;
    let top = r.bottom + 8; if (top + th > innerHeight - 8) top = r.top - th - 8;
    tipEl.style.left = Math.max(8, Math.min(innerWidth - tw - 8, r.left + r.width/2 - tw/2)) + 'px';
    tipEl.style.top = top + 'px'; tipEl.style.opacity = 1;
  }, 400);
});
document.addEventListener('pointerout', e => {
  const el = e.target.closest('[data-tip]');
  if (el && !el.contains(e.relatedTarget)) { clearTimeout(tipTimer); tipEl.style.opacity = 0; }
});

/* Guided tour */
const STEPS = [['#stage','explore'], ['#sectionbar','section'], ['#slicePanel','slice'], ['#chanPanel','channels'],
               ['#regionPanel','regions'], ['#pathPanel','pathways'], ['#condWrap','conditions'], ['#colorByWrap','colorby'], ['#tools','tools']];
let step = -1;
function tour(i) {
  step = i;
  const tr = $('#tour');
  if (i < 0 || i >= STEPS.length) { step = -1; tr.style.display = 'none'; localStorage.setItem('gba.toured', '1'); return; }
  tr.style.display = 'block';
  const [sel, k] = STEPS[i];
  if (COMPACT.matches) { const tab = { '#slicePanel':'plane', '#chanPanel':'channels', '#regionPanel':'regions', '#pathPanel':'pathways' }[sel]; if (tab) setTab(tab); }
  const el = $(sel); el.scrollIntoView?.({ block:COMPACT.matches ? 'nearest' : 'start' });
  const r = el.getBoundingClientRect(), pad = 6;
  Object.assign(tr.querySelector('.spot').style, { left:(r.left-pad)+'px', top:(r.top-pad)+'px', width:(r.width+2*pad)+'px', height:(r.height+2*pad)+'px' });
  const pop = tr.querySelector('.pop'), last = i === STEPS.length - 1;
  pop.innerHTML = `<div class="mono">${i+1} / ${STEPS.length}</div><h3>${t(`tour.${k}.t`)}</h3><p>${t(`tour.${k}.b`)}</p>
    <div class="btns"><button class="skip">${t('tour.skip')}</button>${i ? `<button class="btn back">${t('tour.back')}</button>` : ''}
    <button class="btn primary next">${last ? t('tour.done') : t('tour.next')}</button></div>`;
  pop.querySelector('.skip').onclick = () => tour(-1);
  pop.querySelector('.next').onclick = () => tour(i + 1);
  if (i) pop.querySelector('.back').onclick = () => tour(i - 1);
  const pw = pop.offsetWidth, ph = pop.offsetHeight;
  let left, top;
  if (COMPACT.matches) {                    // put the text on the half the highlight leaves free
    left = (innerWidth - pw)/2; top = r.top + r.height/2 > innerHeight/2 ? 12 : innerHeight - ph - 12;
    if (innerWidth > innerHeight) { left = r.left + r.width/2 > innerWidth/2 ? 12 : innerWidth - pw - 12; top = (innerHeight - ph)/2; }
  } else if (r.width > innerWidth * 0.5) { left = r.left + 32; top = r.top + 32; }
  else if (r.right + 16 + pw < innerWidth) { left = r.right + 16; top = r.top; }
  else if (r.left - 16 - pw > 0) { left = r.left - 16 - pw; top = r.top; }
  else { left = r.left + r.width/2 - pw/2; top = r.bottom + 14 + ph < innerHeight ? r.bottom + 14 : r.top - ph - 14; }
  pop.style.left = Math.max(12, Math.min(innerWidth - pw - 12, left)) + 'px';
  pop.style.top = Math.max(12, Math.min(innerHeight - ph - 12, top)) + 'px';
}

/* ============================================================
   Loop
   ============================================================ */
function resize() {
  const s = canvas.getBoundingClientRect();
  if (!s.width || !s.height) return;
  renderer.setSize(s.width, s.height, false);
  camera.aspect = s.width / s.height; camera.updateProjectionMatrix(); applyShift();
  if (atHome) camera.position.copy(homePos());
  if (step >= 0) tour(step);
}
new ResizeObserver(resize).observe(canvas);

function targetOpacity(i) {
  if (!isShown(i)) return 0;
  const lvl = RM[i].level, sel = state.sel, P = curPath();
  if (P) return P.set.has(i) ? 0.3 : lvl === 0 ? 0.07 : 0.035;   // lobes stay see-through so the traces show
  if (sel == null) return lvl === 0 ? 0.14 : 0.9;
  if (lvl === 0) return sel === ROOT ? 0.4 : 0.06;
  if (sel === ROOT) return 0.5;
  if (lvl === 1) return sel === i ? 0.96 : 0.09;
  if (sel === i) return 0.96;                       // level 2: subregion of the open division
  return RM[sel].level === 1 ? 0.92 : 0.16;
}
function frameLoop() {
  requestAnimationFrame(frameLoop);
  if (state.view !== 'atlas') return;
  // smooth condition morph (all brains live in one registered space, so this is a per-voxel blend)
  const goal = COND[state.cond];
  if (Math.abs(goal.a - curCond.a) + Math.abs(goal.t - curCond.t) > 1e-3) {
    curCond.a += (goal.a - curCond.a) * 0.25; curCond.t += (goal.t - curCond.t) * 0.25;
    if (Math.abs(goal.a - curCond.a) + Math.abs(goal.t - curCond.t) < 6e-3) Object.assign(curCond, goal);
    needSlice = true;
  }
  if (needSlice) { computeSlice(); needSlice = false; needCompose = true; }
  refine();
  if (needCompose) { needCompose = needPanel = needBig = false; compose(); }
  if (needPanel) { needPanel = false; drawPanel(); }
  if (needBig) { needBig = false; drawBig(); }
  if (hoverQueued) doHover();

  REGIONS.forEach((r, i) => {
    const isRoot = i === ROOT, o = targetOpacity(i);
    r.mat.opacity += (o - r.mat.opacity) * 0.12;
    r.mesh.visible = o > 0 || r.mat.opacity > 0.01;
    if (!isRoot) r.mat.depthWrite = r.mat.opacity > 0.6;
    r.mat.color.lerp(r.targetColor, 0.12);
    r.mat.emissive.lerp(r.targetEmissive, 0.12);
    // the part cut away by the section stays as a faint, translucent ghost
    const go = clipOn() ? (isRoot ? Math.max(0.09, r.mat.opacity * 0.5) : r.mat.opacity * 0.07) : 0;
    r.ghostMat.opacity = go;
    r.ghostMat.color.copy(r.mat.color);
    r.ghost.visible = clipOn() && r.mesh.visible && go > 0.004;
  });
  controls.target.lerp(camGoal.target, 0.08);
  if (camGoal.pos) { camera.position.lerp(camGoal.pos, 0.08); if (camera.position.distanceTo(camGoal.pos) < 0.01) camGoal.pos = null; }
  controls.update();
  slideView();
  if (traces) {
    const u = traceMat.uniforms;
    u.uTime.value = REDUCED ? 0 : performance.now()/1000;
    u.uIn.value = REDUCED ? 1 : Math.min(1, u.uIn.value + 0.018);
    camera.updateMatrixWorld(); placeLabels();
  }
  renderer.render(scene, camera);
}

/* init */
applyTheme(state.theme);
setCond(state.cond);
placeCard(); setTab('channels');
document.querySelector('[data-axis="coronal"]').classList.add('on');
applyI18n();
updateColors();
setView(location.hash === '#about' ? 'about' : 'atlas', false);
resize();
frameLoop();
bootProgress(1);
document.body.classList.add('loaded');
if (!localStorage.getItem('gba.toured') && state.view === 'atlas') setTimeout(() => tour(0), 900);
