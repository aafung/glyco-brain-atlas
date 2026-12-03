import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { buildContours } from './contours.js?v=2';
import { I18N, REGION_NAMES } from './i18n.js?v=3';

const $ = s => document.querySelector(s);
const state = {
  cond:'young', diff:false, axis:'coronal', t:0.1, clip:true, sel:null, focus:3,
  colorBy:'anatomy', outlines:true, view:'atlas',
  lang: localStorage.getItem('gba.lang') || 'en',
  theme: localStorage.getItem('gba.theme') || 'dark',
};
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
const [META, LAB, GLTF] = await Promise.all([
  fetch('data/regions.json').then(r => r.json()),
  fetch('data/labels50.bin.gz').then(r => r.arrayBuffer()).then(gunzipMaybe),
  new GLTFLoader().loadAsync('data/brain.glb'),
]);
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
const isShown = i => RM[i].level === 0 || (RM[i].level === 1 ? i !== expanded() || !CHILDREN[i].length : parentOf(i) === expanded());
const inSel = d => state.sel == null || state.sel === ROOT || d === state.sel || (d >= 0 && parentOf(d) === state.sel);
// finest label -> region index to display at the current drill-down level
const DISP = new Int16Array(NREG);
function updateDisp() {
  const ex = expanded();
  DISP[0] = -1;
  for (let L = 1; L < NREG; L++) {
    const i = L - 1;
    DISP[L] = RM[i].level === 2 && parentOf(i) !== ex ? parentOf(i) : i;
  }
}
updateDisp();

/* ============================================================
   Synthetic channel model on real anatomy (stand-in for registered OME-Zarr)
   ============================================================ */
const CHANNELS = [
  { name:'DAPI',             kind:'nuclear', color:[0.32,0.50,1.00], gain:1.3, on:true  },
  { name:'NeuN',             kind:'protein', color:[0.25,0.88,0.55], gain:1.5, on:false },
  { name:'GFAP',             kind:'protein', color:[1.00,0.70,0.15], gain:1.6, on:true  },
  { name:'α2,6-Sia (SNA)',   kind:'glycan',  color:[1.00,0.32,0.86], gain:1.5, on:true  },
  { name:'Core Fuc (AAL)',   kind:'glycan',  color:[0.20,0.84,1.00], gain:1.6, on:false },
  { name:'High-Man (ConA)',  kind:'glycan',  color:[1.00,0.38,0.30], gain:1.6, on:false },
];
const NC = CHANNELS.length;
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
const BASE = new Float32Array(NREG*NC), AGE = new Float32Array(NREG*NC), TIS = new Uint8Array(NREG);
RM.forEach((r, i) => {
  let p = PROFILES[r.acronym];
  if (!p) {
    const q = PROFILES[RM[divOf(i)].acronym] || PROFILES.root;
    p = r.level === 2
      ? { base:q.base.map((v, c) => v*(0.8 + 0.4*hash01(r.acronym + c))), age:q.age.map((v, c) => v*(0.7 + 0.6*hash01(r.acronym + 'a' + c))) }
      : q;
  }
  BASE.set(p.base, r.index*NC); AGE.set(p.age, r.index*NC);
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
const PB = new Float32Array(NC), PA = new Float32Array(NC), PT = new Float32Array(NC);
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
    for (let ch = 0; ch < NC; ch++) { PB[ch] += BASE[L*NC+ch]*w; PA[ch] += AGE[L*NC+ch]*w; }
  }
  if (tis < 0.02) return tis;
  for (let ch = 0; ch < NC; ch++) { PB[ch] /= tis; PA[ch] /= tis; }
  const xr = 0.74*x + 0.52*y + 0.42*z, yr = -0.6*x + 0.78*y + 0.17*z, zr = -0.3*x - 0.35*y + 0.89*z;
  const nuc = smooth(0.66, 0.78, 0.65*vnoise(xr*46+3, yr*46, zr*46) + 0.35*vnoise(yr*83, zr*83+9, xr*83));
  const fib = 0.6*vnoise(xr*11+11, yr*11+5, zr*11) + 0.4*vnoise(zr*27, xr*27+4, yr*27);
  const low = vnoise(xr*3+20, yr*3, zr*3+7);
  PT[0] = 0.12 + 1.1*nuc; PT[1] = 0.3 + 0.9*nuc; PT[2] = 0.35 + 0.9*fib*fib*1.6;
  PT[3] = 0.72 + 0.5*low; PT[4] = 0.72 + 0.5*low; PT[5] = 0.75 + 0.4*fib;
  return tis;
}
function partsToCond(cond, out) {
  for (let ch = 0; ch < NC; ch++) {
    const e = cond.a * (1 - cond.t * REV[ch]);
    out[ch] = clamp01((PB[ch] + e*PA[ch]) * PT[ch] * 0.75);
  }
}
function sample(x, y, z, cond, out) {
  const tis = sampleParts(x, y, z);
  if (tis < 0.5) { out.fill(0); return tis; }
  partsToCond(cond, out);
  return tis;
}

// Per-region means per condition (sparse voxel grid) → info cards & 3D coloring
const STATS = RM.map(() => ({}));
const STAT_MAX = new Array(NC).fill(0), STAT_MIN = new Array(NC).fill(Infinity);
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

/* ============================================================
   3D scene
   ============================================================ */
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
const planePos = () => state.t * AXES[state.axis].ext * 0.98;

function updatePlane() {
  const a = AXES[state.axis], p = planePos();
  planeMesh.scale.set(a.w, a.h, 1);
  planeMesh.rotation.set(...a.rot);
  planeMesh.position.set(...a.at(p));
  clipPlane.normal.set(...a.n);
  clipPlane.constant = state.clip ? p : 1e3;
  ghostPlane.normal.set(...a.n).negate();
  ghostPlane.constant = -p;
  const meta = `${t('axis.'+state.axis)} · ${a.ccf} ${(a.toUm(p)/1000).toFixed(2)} mm`;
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
  const a = AXES[state.axis], s = long / Math.max(a.w, a.h);
  const W = Math.round(a.w*s), H = Math.round(a.h*s), n = W*H;
  return { W, H, long, row:0, a, p:planePos(), cond:{ ...curCond }, vals:new Float32Array(n*NC), young:state.diff ? new Float32Array(n*NC) : null, mask:new Uint8Array(n) };
}
const rowTmp = new Float32Array(NC);
function sampleRow(q) {
  const j = q.row++;
  for (let i = 0; i < q.W; i++) {
    const [x, y, z] = q.a.map((i+0.5)/q.W, (j+0.5)/q.H, q.p), k = j*q.W + i;
    if (sampleParts(x, y, z) < 0.02) continue;    // slightly past the tissue edge; the vector outline trims it
    q.mask[k] = 1;
    partsToCond(q.cond, rowTmp); q.vals.set(rowTmp, k*NC);
    if (q.young) { partsToCond(COND.young, rowTmp); q.young.set(rowTmp, k*NC); }
  }
}
function computeSlice() {
  const q = newSlice(LOW);
  while (q.row < q.H) sampleRow(q);
  cur = q; job = null; idleSince = performance.now();
}
function refine() {
  const want = bigOpen() ? HIGH_OPEN : HIGH;
  if (!cur || cur.long >= want || performance.now() - idleSince < 160) return;
  if (!job || job.long !== want) job = newSlice(want);
  const end = performance.now() + 8;
  while (job.row < job.H && performance.now() < end) sampleRow(job);
  if (job.row >= job.H) { cur = job; job = null; needCompose = true; }
}

const fluorCanvas = document.createElement('canvas');   // colored pixels, before outlines
function composeFluor() {
  const { W, H, vals, young, mask } = cur;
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
      for (const c of vis) { const ch = CHANNELS[c], v = Math.min(1, vals[k*NC+c]*ch.gain); r += ch.color[0]*v; g += ch.color[1]*v; b += ch.color[2]*v; }
    }
    const o = k*4;
    d[o] = Math.min(255, r*255); d[o+1] = Math.min(255, g*255); d[o+2] = Math.min(255, b*255); d[o+3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

// Vector paths for the current plane, selection and drill-down level
let vec = null;
function updateVectors() {
  const a = AXES[state.axis];
  const q = Math.floor(a.toUm(planePos()) / VU), id = [state.axis, q, expanded()].join();
  if (vec?.id !== id) {
    const paths = buildContours(a.cols, a.rows, (c, r) => DISP[a.lab(c, r, q)]);
    const all = paths(i => i), lines = new Path2D();
    all.forEach(p => lines.addPath(p));
    const [u0, v0] = a.uv(0, 0), [u1, v1] = a.uv(1, 1);
    vec = { id, paths, all, lines, tissue:paths(i => TIS[i+1] ? 1 : -1).get(1), u0, v0, du:u1-u0, dv:v1-v0, sel:NaN };
  }
  if (vec.sel !== state.sel) { vec.sel = state.sel; vec.dim = vec.paths(i => inSel(i) ? -1 : 1).get(1); }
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
  const a = AXES[state.axis], s = TEX_LONG / Math.max(a.w, a.h), w = Math.round(a.w*s), h = Math.round(a.h*s);
  if (fitCanvas(texCanvas, w, h) || !planeTex) rebuildTex();
  drawSection(texCanvas.getContext('2d'), w, h, state.colorBy === 'channels' ? 'fluor' : 'anat', 2.2);
  planeTex.needsUpdate = true;
}
// Section box inside a canvas element, in CSS px
function fitBox(el) {
  const a = AXES[state.axis], w = el.clientWidth, h = el.clientHeight, s = Math.min(w/a.w, h/a.h);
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
  CHANNELS.forEach((c, ci) => {
    if (!c.on) return;
    const v = clamp01((st[ci] - STAT_MIN[ci]) / Math.max(1e-6, STAT_MAX[ci] - STAT_MIN[ci]) * c.gain * 0.6);
    r += c.color[0]*v; g += c.color[1]*v; b += c.color[2]*v;
  });
  return new THREE.Color().setRGB(Math.min(1, r), Math.min(1, g), Math.min(1, b), THREE.SRGBColorSpace);
}
function updateColors() {
  REGIONS.forEach((r, i) => {
    r.targetColor = regionColor(i);
    r.targetEmissive = state.sel === i ? r.targetColor.clone().multiplyScalar(0.22) : new THREE.Color(0);
  });
}
const camGoal = { target:new THREE.Vector3(), pos:null };
function setSel(i) {
  const had = state.sel;
  state.sel = (i == null || i < 0) ? null : i;
  camGoal.target.copy(state.sel == null || state.sel === ROOT ? new THREE.Vector3() : REGIONS[state.sel].center);
  updateDisp(); updateColors(); renderCard(); renderRegionList(); needCompose = true;
  const tab = $('aside').dataset.tab;
  if (state.sel == null) { if (tab === 'region') setTab('plane'); }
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
  $('#tabs [data-tab="region"]').disabled = state.sel == null;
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
    <div class="legend mono">${COND_KEYS.map(k => `<span><i></i>${t('cond.'+k)}</span>`).join('')}</div>
    ${CHANNELS.map((c, ci) => {
      const v = COND_KEYS.map(k => STATS[state.sel][k][ci]);
      const dv = (v[1]-v[0]) / Math.max(1e-6, v[0]) * 100;
      return `<div class="statrow ${ci === state.focus ? 'f' : ''}" data-ci="${ci}">
        <div><div class="cn"><i style="background:${hex(c)}"></i>${c.name}</div>
        <div class="mono">${t('card.agedVsYoung')} ${dv >= 0 ? '+' : ''}${dv.toFixed(0)}%</div></div>
        <div class="bars">${v.map((x, k) => `<div class="b ${COND_KEYS[k] === state.cond ? 'cur' : ''}" style="width:${Math.min(100, x/STAT_MAX[ci]*100)}%;--c:${hex(c)}"></div>`).join('')}</div>
      </div>`;
    }).join('')}
    <p class="foot mono">${t('card.foot')}</p>`;
  card.classList.remove('hidden');
  card.querySelector('.x').onclick = () => setSel(null);
  card.querySelectorAll('.statrow').forEach(el => el.onclick = () => setFocus(+el.dataset.ci));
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
  document.querySelectorAll('.rchip').forEach(b => b.onclick = () => {
    const i = +b.dataset.i;
    setSel(state.sel === i ? (REGIONS[i].level === 2 ? parentOf(i) : null) : i);
  });
  $('#subBack')?.addEventListener('click', () => setSel(null));
}

/* ============================================================
   Channels panel
   ============================================================ */
function renderChannels() {
  $('#chanList').innerHTML = CHANNELS.map((c, i) => `
    <div class="chan ${i === state.focus ? 'focus' : ''}" data-i="${i}">
      <button class="sw ${c.on ? 'on' : ''}" style="--c:${hex(c)}" data-tip="tip.toggle" aria-label="toggle ${c.name}"></button>
      <div class="cname"><span>${c.name}</span><span class="tag">${t('kind.'+c.kind)}</span></div>
      <input type="range" min="0.4" max="3" step="0.01" value="${c.gain}" data-tip="tip.gain" aria-label="gain ${c.name}">
    </div>`).join('');
  document.querySelectorAll('.chan').forEach(row => {
    const i = +row.dataset.i;
    row.onclick = () => setFocus(i);
    row.querySelector('.sw').onclick = e => { e.stopPropagation(); CHANNELS[i].on = !CHANNELS[i].on; e.currentTarget.classList.toggle('on'); updateColors(); needCompose = true; };
    const sl = row.querySelector('input');
    sl.onclick = e => e.stopPropagation();
    sl.oninput = () => { CHANNELS[i].gain = +sl.value; updateColors(); needCompose = true; };
  });
}
function setFocus(i) {
  state.focus = i;
  document.querySelectorAll('.chan').forEach(r => r.classList.toggle('focus', +r.dataset.i === i));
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
$('#diff').onchange = e => { state.diff = e.target.checked; needSlice = true; updateColors(); };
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
  renderChannels(); renderColorBy(); renderCard(); renderRegionList(); updatePlane();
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
  const pickables = [planeMesh, ...REGIONS.filter(rg => rg.mesh.visible && isShown(rg.i)).map(rg => rg.mesh)];
  const hits = ray.intersectObjects(pickables, false)
    .filter(h => h.object === planeMesh || !state.clip || clipPlane.distanceToPoint(h.point) >= -1e-4);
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
  if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < slop(e)) setSel(pick(e, true));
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
  const pt = AXES[state.axis].map(u, v, planePos()), L = regionAt(...pt);
  return L ? { pt, L } : null;
};
const hv = new Float32Array(NC), hy = new Float32Array(NC);
function hoverSection(hit) {
  if (!hit) return leaveSection();
  marker.position.set(...hit.pt); marker.visible = true;
  const [ap, dv, ml] = toCCF(...hit.pt).map(v => (v/1000).toFixed(2));
  const r = REGIONS[hit.L-1], tissue = sample(...hit.pt, curCond, hv) >= 0.5;
  if (tissue && state.diff) sample(...hit.pt, COND.young, hy);
  const chans = !tissue ? [] : state.diff
    ? [`Δ ${CHANNELS[state.focus].name.split(' ')[0]} ${(hv[state.focus] - hy[state.focus]).toFixed(2)}`]
    : CHANNELS.map((c, ci) => c.on ? `${c.name.split(' ')[0]} ${hv[ci].toFixed(2)}` : null).filter(Boolean);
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
               ['#regionPanel','regions'], ['#condWrap','conditions'], ['#colorByWrap','colorby'], ['#tools','tools']];
let step = -1;
function tour(i) {
  step = i;
  const tr = $('#tour');
  if (i < 0 || i >= STEPS.length) { step = -1; tr.style.display = 'none'; localStorage.setItem('gba.toured', '1'); return; }
  tr.style.display = 'block';
  const [sel, k] = STEPS[i];
  if (COMPACT.matches) { const tab = { '#slicePanel':'plane', '#chanPanel':'channels', '#regionPanel':'regions' }[sel]; if (tab) setTab(tab); }
  const el = $(sel); el.scrollIntoView?.({ block:'nearest' });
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
  camera.aspect = s.width / s.height; camera.updateProjectionMatrix();
  if (atHome) camera.position.copy(homePos());
  if (step >= 0) tour(step);
}
new ResizeObserver(resize).observe(canvas);

function targetOpacity(i) {
  if (!isShown(i)) return 0;
  const lvl = RM[i].level, sel = state.sel;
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
    const go = state.clip ? (isRoot ? Math.max(0.09, r.mat.opacity * 0.5) : r.mat.opacity * 0.07) : 0;
    r.ghostMat.opacity = go;
    r.ghostMat.color.copy(r.mat.color);
    r.ghost.visible = state.clip && r.mesh.visible && go > 0.004;
  });
  controls.target.lerp(camGoal.target, 0.08);
  if (camGoal.pos) { camera.position.lerp(camGoal.pos, 0.08); if (camera.position.distanceTo(camGoal.pos) < 0.01) camGoal.pos = null; }
  controls.update();
  renderer.render(scene, camera);
}

/* init */
applyTheme(state.theme);
setCond(state.cond);
placeCard(); setTab('plane');
document.querySelector('[data-axis="coronal"]').classList.add('on');
applyI18n();
updateColors();
setView(location.hash === '#about' ? 'about' : 'atlas', false);
resize();
frameLoop();
document.body.classList.add('loaded');
if (!localStorage.getItem('gba.toured') && state.view === 'atlas') setTimeout(() => tour(0), 900);
