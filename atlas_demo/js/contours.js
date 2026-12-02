// Vector region boundaries from a 2D label grid.
// Neighbouring regions share the same smoothed vertices, so they meet without gaps or overlaps.
// Coordinates are grid units: cell (c, r) covers [c, c+1] x [r, r+1].

// at(c, r) -> integer label, < 0 outside. Cells beyond the grid count as outside.
export function buildContours(cols, rows, at) {
  const CW = cols + 2, CH = rows + 2, VW = CW + 1, VH = CH + 1;   // one cell of padding closes every outline
  const lab = new Int16Array(CW*CH).fill(-1);
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) lab[(r+1)*CW + c+1] = at(c, r);

  // boundary graph: vertex -> up to 4 neighbours, where the two cells along the edge differ
  const nv = VW*VH, STEP = [1, VW, -1, -VW];   // 0 right, 1 down, 2 left, 3 up
  const px = new Float32Array(nv), py = new Float32Array(nv), bits = new Uint8Array(nv), deg = new Uint8Array(nv);
  const link = (a, b, dir) => { bits[a] |= 1 << dir; bits[b] |= 1 << (dir + 2); deg[a]++; deg[b]++; };
  for (let r = 1; r < CH; r++) for (let c = 1; c < CW; c++) {
    const k = r*CW + c, v = r*VW + c;
    if (lab[k] !== lab[k-CW]) link(v, v+1, 0);
    if (lab[k] !== lab[k-1]) link(v, v+VW, 1);
  }
  const active = [];
  for (let v = 0; v < nv; v++) if (deg[v]) { active.push(v); px[v] = v % VW - 1; py[v] = Math.floor(v / VW) - 1; }

  // Taubin smoothing: removes the voxel staircase without shrinking small regions
  const nx = new Float32Array(nv), ny = new Float32Array(nv);
  for (let it = 0; it < 60; it++) {
    const w = it % 2 ? -0.53 : 0.5;
    for (const v of active) {
      let sx = 0, sy = 0;
      for (let d = 0; d < 4; d++) if (bits[v] >> d & 1) { const u = v + STEP[d]; sx += px[u]; sy += py[u]; }
      nx[v] = px[v] + w*(sx/deg[v] - px[v]); ny[v] = py[v] + w*(sy/deg[v] - py[v]);
    }
    for (const v of active) { px[v] = nx[v]; py[v] = ny[v]; }
  }

  // Closed outlines per group; group(label) returns an integer, or < 0 to skip. -> Map(group -> Path2D)
  return function paths(group) {
    const g = new Int16Array(lab.length);
    for (let k = 0; k < lab.length; k++) g[k] = lab[k] < 0 ? -1 : group(lab[k]);
    // cell to the right-hand and left-hand side of the directed edge leaving v
    const rightCell = (v, d) => { const c = v % VW, r = (v - c)/VW; return (d === 0 || d === 3 ? r - (d === 3) : d === 1 ? r : r - 1)*CW + (d === 0 || d === 3 ? c : c - 1); };
    const leftCell  = (v, d) => rightCell(v, d) + (d === 0 ? -CW : d === 1 ? 1 : d === 2 ? CW : -1);
    const owner = (v, d) => {
      if (!(bits[v] >> d & 1)) return -1;
      const a = g[rightCell(v, d)];
      return a >= 0 && a !== g[leftCell(v, d)] ? a : -1;
    };
    const seen = new Uint8Array(nv*4), out = new Map();
    for (const v0 of active) for (let d0 = 0; d0 < 4; d0++) {
      const own = seen[v0*4 + d0] ? -1 : owner(v0, d0);
      if (own < 0) continue;
      const loop = [];
      let v = v0, d = d0;
      while (!seen[v*4 + d]) {
        seen[v*4 + d] = 1; loop.push(v);
        v += STEP[d];
        const turns = [(d+1) & 3, d, (d+3) & 3];
        const nd = turns.find(q => owner(v, q) === own);
        if (nd === undefined) break;
        d = nd;
      }
      if (!out.has(own)) out.set(own, new Path2D());
      const path = out.get(own), n = loop.length;
      const mx = i => (px[loop[i]] + px[loop[(i+1) % n]])/2, my = i => (py[loop[i]] + py[loop[(i+1) % n]])/2;
      path.moveTo(mx(n-1), my(n-1));
      for (let i = 0; i < n; i++) {
        const u = loop[i];
        if (deg[u] === 2) path.quadraticCurveTo(px[u], py[u], mx(i), my(i));
        else { path.lineTo(px[u], py[u]); path.lineTo(mx(i), my(i)); }   // junctions stay exact so regions meet there
      }
      path.closePath();
    }
    return out;
  };
}
