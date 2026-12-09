/* MatSimPy structure viewer: ball-and-stick in WebGL (three.js), with a 2D canvas fallback.
   Ported from the crystview-mini renderer (viewer3d.js / viewer.js). It only draws the scene that
   matsimpy.visualize.scene() computed: atoms (Cartesian angstrom), per-element colour and ball radius,
   bonds as [i, j, na, nb, nc] (atom j shifted by that lattice image) and the cell (null for a molecule).
   Usage: MatSimPyViewer(hostElement, scene, {labels: false}). */
(function () {
'use strict';

function prepare(scene) {
  const cell = scene.lattice_matrix;
  const pts = scene.atoms.map(a => ({ e: a.element, p: a.position }));
  const shift = (img) => [0, 1, 2].map(k => cell ? img[0] * cell[0][k] + img[1] * cell[1][k] + img[2] * cell[2][k] : 0);
  // every bond is drawn as two half-sticks, each in its atom's colour; a bond through a periodic
  // boundary becomes a short stick pointing out of the cell at both ends
  const halves = [];
  for (const [i, j, a, b, c] of scene.bonds) {
    const t = shift([a, b, c]), pi = pts[i].p, pj = pts[j].p;
    const mid = [0, 1, 2].map(k => (pi[k] + pj[k] + t[k]) / 2);
    halves.push({ e: pts[i].e, from: pi, to: mid });
    halves.push({ e: pts[j].e, from: pj, to: [0, 1, 2].map(k => mid[k] - t[k]) });
  }
  const corners = cell ? [...Array(8).keys()].map(i => [0, 1, 2].map(k => (i & 1) * cell[0][k] + ((i >> 1) & 1) * cell[1][k] + ((i >> 2) & 1) * cell[2][k])) : null;
  const edges = [];
  if (cell) for (let i = 0; i < 8; i++) for (const bit of [1, 2, 4]) if (!(i & bit)) edges.push([i, i | bit]);
  const counts = {};
  pts.forEach(a => counts[a.e] = (counts[a.e] || 0) + 1);
  return { pts, halves, corners, edges, counts, styles: scene.styles };
}

function toolbar(host, s, opts) {
  host.innerHTML = `<div class="msp-toolbar"><button data-view="perspective">Oblique</button><button data-view="top">Top</button>` +
    `<button data-view="side">Side</button><button data-view="plus" aria-label="zoom in">+</button><button data-view="minus" aria-label="zoom out">−</button>` +
    (s.corners ? '<label><input type="checkbox" data-control="cell" checked>Cell</label>' : '') +
    `<label><input type="checkbox" data-control="labels" ${opts.labels ? 'checked' : ''}>Symbols</label></div>` +
    '<div class="msp-view"></div><div class="msp-legend"></div>';
  host.querySelector('.msp-legend').innerHTML = Object.entries(s.counts).map(([e, n]) =>
    `<span><i style="background:${s.styles[e].color}"></i>${e} · ${n}</span>`).join('');
  return host.querySelector('.msp-view');
}

function bounds(s, withCell) {
  const all = s.pts.map(a => a.p).concat(withCell && s.corners ? s.corners : []);
  const lo = [0, 1, 2].map(k => Math.min(...all.map(p => p[k]))), hi = [0, 1, 2].map(k => Math.max(...all.map(p => p[k])));
  return { center: lo.map((v, k) => (v + hi[k]) / 2), radius: Math.max(3, Math.hypot(...hi.map((v, k) => v - lo[k])) / 2 + 1.5) };
}

class Viewer3D {
  constructor(host, s, opts) {
    const T = THREE;
    this.s = s; this.showCell = !!s.corners; this.labels = !!opts.labels;
    this.box = toolbar(host, s, opts);
    this.renderer = new T.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setClearColor(0xf3f7f8);
    this.box.appendChild(this.renderer.domElement);
    this.scene = new T.Scene();
    this.camera = new T.PerspectiveCamera(35, 1, 0.1, 5000);
    this.camera.up.set(0, 0, 1);
    this.scene.add(new T.HemisphereLight(0xffffff, 0x8a9aa0, 0.75));
    const key = new T.DirectionalLight(0xffffff, 0.75); key.position.set(1, -1.5, 2); this.camera.add(key);
    this.scene.add(this.camera);
    this.controls = new T.OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.addEventListener('change', () => this.render());
    this.labelBox = document.createElement('div'); this.labelBox.className = 'msp-labels'; this.box.appendChild(this.labelBox);
    this.mats = {};
    this.build();
    host.querySelectorAll('[data-view]').forEach(b => b.onclick = () => this.view(b.dataset.view));
    const cellBox = host.querySelector('[data-control="cell"]');
    if (cellBox) cellBox.onchange = e => { this.showCell = e.target.checked; this.cellLines.visible = this.showCell; this.render(); };
    host.querySelector('[data-control="labels"]').onchange = e => { this.labels = e.target.checked; this.render(); };
    new ResizeObserver(() => this.fit()).observe(this.box);
    this.fit(); this.view('perspective');
    const loop = () => { requestAnimationFrame(loop); if (this.controls.update()) this.render(); };
    loop();
  }
  mat(e) {
    if (!this.mats[e]) this.mats[e] = new THREE.MeshStandardMaterial({ color: this.s.styles[e].color, roughness: 0.42, metalness: 0.08 });
    return this.mats[e];
  }
  build() {
    const T = THREE, s = this.s, m = new T.Matrix4(), q = new T.Quaternion(), v = new T.Vector3(), sc = new T.Vector3();
    const sphere = new T.SphereGeometry(1, 28, 20), stick = new T.CylinderGeometry(1, 1, 1, 14, 1), up = new T.Vector3(0, 1, 0);
    const group = (items) => { const g = {}; items.forEach(x => (g[x.e] = g[x.e] || []).push(x)); return g; };
    for (const [e, atoms] of Object.entries(group(s.pts))) {
      const mesh = new T.InstancedMesh(sphere, this.mat(e), atoms.length), r = s.styles[e].radius;
      atoms.forEach((a, k) => { m.compose(v.set(...a.p), q.identity(), sc.set(r, r, r)); mesh.setMatrixAt(k, m); });
      this.scene.add(mesh);
    }
    for (const [e, sticks] of Object.entries(group(s.halves))) {
      const mesh = new T.InstancedMesh(stick, this.mat(e), sticks.length);
      sticks.forEach(({ from: f, to: t }, k) => {
        const dir = new T.Vector3(t[0] - f[0], t[1] - f[1], t[2] - f[2]), len = dir.length();
        q.setFromUnitVectors(up, dir.normalize());
        m.compose(v.set((f[0] + t[0]) / 2, (f[1] + t[1]) / 2, (f[2] + t[2]) / 2), q, sc.set(0.12, len, 0.12));
        mesh.setMatrixAt(k, m);
      });
      this.scene.add(mesh);
    }
    this.cellLines = new T.Group();
    if (s.corners) {
      const seg = s.edges.flatMap(([a, b]) => [new T.Vector3(...s.corners[a]), new T.Vector3(...s.corners[b])]);
      this.cellLines.add(new T.LineSegments(new T.BufferGeometry().setFromPoints(seg), new T.LineBasicMaterial({ color: 0x7f9aa3 })));
    }
    this.scene.add(this.cellLines);
    const b = bounds(s, true);
    this.center = new T.Vector3(...b.center); this.radius = b.radius;
  }
  view(kind) {
    const cam = this.camera;
    if (kind === 'plus' || kind === 'minus') {
      cam.position.sub(this.controls.target).multiplyScalar(kind === 'plus' ? 1 / 1.2 : 1.2).add(this.controls.target); this.render(); return;
    }
    const dir = { top: [0, -0.0001, 1], side: [0, -1, 0.0001] }[kind] || [0.55, -1, 0.75];
    const dist = this.radius / Math.tan(cam.fov * Math.PI / 360) * 1.05;
    this.controls.target.copy(this.center);
    cam.position.copy(this.center).add(new THREE.Vector3(...dir).normalize().multiplyScalar(dist));
    cam.lookAt(this.center); this.render();
  }
  fit() {
    const w = this.box.clientWidth, h = this.box.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false); this.camera.aspect = w / h; this.camera.updateProjectionMatrix(); this.render();
  }
  render() {
    this.renderer.render(this.scene, this.camera);
    const w = this.box.clientWidth, h = this.box.clientHeight;
    const proj = p => { const v = new THREE.Vector3(...p).project(this.camera); return [(v.x + 1) / 2 * w, (1 - v.y) / 2 * h, v.z]; };
    let html = '';
    if (this.showCell && this.s.corners) html += [1, 2, 4].map((c, i) => { const [x, y] = proj(this.s.corners[c]); return `<b style="left:${x + 4}px;top:${y - 14}px">${'abc'[i]}</b>`; }).join('');
    if (this.labels) html += this.s.pts.map(a => { const [x, y, z] = proj(a.p); return z < 1 ? `<span style="left:${x + 6}px;top:${y - 8}px">${a.e}</span>` : ''; }).join('');
    this.labelBox.innerHTML = html;
  }
}

class Viewer2D {
  constructor(host, s, opts) {
    this.s = s; this.showCell = !!s.corners; this.labels = !!opts.labels; this.yaw = -0.35; this.pitch = 0.85; this.zoom = 1;
    const box = toolbar(host, s, opts);
    this.canvas = document.createElement('canvas'); this.canvas.tabIndex = 0; box.appendChild(this.canvas);
    this.ctx = this.canvas.getContext('2d');
    if (!this.ctx) throw Error('this browser has neither WebGL nor a 2D canvas');
    host.querySelectorAll('[data-view]').forEach(b => b.onclick = () => {
      const v = b.dataset.view;
      if (v === 'plus' || v === 'minus') this.zoom = Math.max(0.2, Math.min(5, this.zoom * (v === 'plus' ? 1.2 : 1 / 1.2)));
      else { this.zoom = 1; this.yaw = v === 'top' ? 0 : -0.35; this.pitch = v === 'top' ? 0 : v === 'side' ? Math.PI / 2 : 0.85; }
      this.draw();
    });
    const cellBox = host.querySelector('[data-control="cell"]');
    if (cellBox) cellBox.onchange = e => { this.showCell = e.target.checked; this.draw(); };
    host.querySelector('[data-control="labels"]').onchange = e => { this.labels = e.target.checked; this.draw(); };
    let drag = null;
    this.canvas.onpointerdown = e => { drag = [e.clientX, e.clientY]; this.canvas.setPointerCapture(e.pointerId); };
    this.canvas.onpointermove = e => { if (!drag) return; this.yaw += (e.clientX - drag[0]) * 0.008; this.pitch += (e.clientY - drag[1]) * 0.008; drag = [e.clientX, e.clientY]; this.draw(); };
    this.canvas.onpointerup = this.canvas.onpointercancel = () => drag = null;
    this.canvas.onwheel = e => { e.preventDefault(); this.zoom = Math.max(0.2, Math.min(5, this.zoom * Math.exp(-e.deltaY * 0.001))); this.draw(); };
    this.center = bounds(s, false).center;
    new ResizeObserver(() => this.draw()).observe(box);
    this.draw();
  }
  draw() {
    const c = this.canvas, ctx = this.ctx, w = c.clientWidth, h = c.clientHeight, s = this.s;
    if (!w || !h) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    c.width = w * dpr; c.height = h * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#f3f7f8'; ctx.fillRect(0, 0, w, h);
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const rot = p => { const [x, y, z] = p.map((v, k) => v - this.center[k]), u = x * cy - y * sy, v = x * sy + y * cy; return [u, v * cp - z * sp, v * sp + z * cp]; };
    const atoms = s.pts.map(a => rot(a.p)), corners = s.corners ? s.corners.map(rot) : [];
    const fit = this.showCell ? atoms.concat(corners) : atoms;
    const mx = Math.max(...fit.map(p => Math.abs(p[0]))), my = Math.max(...fit.map(p => Math.abs(p[1])));
    const scale = Math.min((w - 60) / Math.max(2 * mx, 3), (h - 50) / Math.max(2 * my, 3)) * this.zoom;
    const scr = p => [w / 2 + p[0] * scale, h / 2 - p[1] * scale, p[2]];
    const line = (a, b, color, width) => { ctx.strokeStyle = color; ctx.lineWidth = width; ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); };
    if (this.showCell && s.corners) {
      const cs = corners.map(scr);
      s.edges.forEach(([a, b]) => line(cs[a], cs[b], '#b9c8cd', 1));
      ctx.font = '12px sans-serif'; ctx.fillStyle = '#56717a';
      [1, 2, 4].forEach((i, k) => ctx.fillText('abc'[k], cs[i][0] + 5, cs[i][1] - 5));
    }
    s.halves.forEach(b => line(scr(rot(b.from)), scr(rot(b.to)), s.styles[b.e].color, Math.max(1, Math.min(5, scale * 0.12))));
    s.pts.map((a, i) => ({ e: a.e, q: scr(atoms[i]) })).sort((a, b) => a.q[2] - b.q[2]).forEach(a => {
      const r = Math.max(2, s.styles[a.e].radius * scale);
      ctx.fillStyle = s.styles[a.e].color; ctx.strokeStyle = '#51636a'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.arc(a.q[0], a.q[1], r, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      if (this.labels) { ctx.fillStyle = '#1c343c'; ctx.font = '12px sans-serif'; ctx.fillText(a.e, a.q[0] + r + 3, a.q[1] + 4); }
    });
  }
}

function webgl() {
  try { const c = document.createElement('canvas'); return !!(window.THREE && (c.getContext('webgl2') || c.getContext('webgl'))); }
  catch (e) { return false; }
}

window.MatSimPyViewer = function (host, scene, opts) {
  const s = prepare(scene);
  opts = opts || {};
  if (webgl()) {
    try { return new Viewer3D(host, s, opts); } catch (e) { console.warn('WebGL rendering failed; using the 2D view', e); }
  }
  return new Viewer2D(host, s, opts);
};
})();
