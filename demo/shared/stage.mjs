// The 3D viewer: a floor, light, shadows and N side-by-side columns, one per character, like a desktop demo's
// split screen: every column has its own camera following its own character, all columns share the orbit angle and
// distance (drag to orbit, wheel / pinch to zoom), and each column draws only its own objects (THREE layers: column i
// = layer i + 1, layer 0 = shared scenery). MuJoCo's world: z up, metres.
//
//   const stage = new Stage(view);                          // view = the .view element (a canvas is added)
//   stage.setColumns([{ title: 'Ours (G + π, physics)', color: cssVar('--role-phys') }, ...]);
//   stage.add(actor.object, 0);                             // column index, or -1 = every column (scenery)
//   stage.follow(0, actor.root);                            // the camera target of column 0 (a Vector3 that moves)
//   stage.onFrame = (dt) => { ...pose actors... };          // before each render
//
// Camera modes: 'follow' (default: the target is tracked, smoothed), 'fixed' (the camera stays where it is).
// Ragdolls beside their characters (shared/rig.mjs BESIDE, an actor with mesh and ragdoll both on): before a column
// renders, they move BESIDE_M along its camera's right, and a column following such an actor aims half way between them.
// Subclasses can override setupCamera(column, height) (aspect, field of view, view offset).
// Scale: the default distance (7 m at a 35 deg field of view) puts a 1.7 m character at ~37 % of the view's height; a
// narrow column widens its field of view only as far as it takes to keep MIN_SPAN metres across at the character, so
// the characters keep one size from one to four columns. The floor is a shader grid (1 m checker, crisp 1 m lines,
// faint 0.25 m lines, antialiased by screen-space derivatives) in the --scene-floor* / --scene-grid* colours.

import * as THREE from 'three';
import { cssVar, paperLink } from './page.mjs';
import { BESIDE, BESIDE_M } from './rig.mjs';

THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
const MAX_COLUMNS = 6;
const MIN_SPAN = 2.2; // m across at the look-at point that a narrow column keeps in view
const MAX_FOV = 48; // deg

export class Stage {
  constructor(view, { fov = 35, distance = 7.0, azimuth = -0.6, elevation = 0.28, height = 0.95, shadows = true, dpr = 2 } = {}) {
    this.view = view;
    const canvas = document.createElement('canvas');
    view.prepend(canvas);
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    renderer.setPixelRatio(Math.min(devicePixelRatio, dpr));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.0;
    renderer.shadowMap.enabled = shadows;
    renderer.shadowMap.type = THREE.PCFShadowMap;
    renderer.setScissorTest(true);
    this.renderer = renderer;
    this.canvas = canvas;
    this.scene = new THREE.Scene();
    this.orbit = { azimuth, elevation, distance, height, fov };
    this.baseDistance = distance; // pages that refit the distance (e.g. to a span) scale from this, so one shared default sets every page's character size
    this.mode = 'follow';
    this.columns = [];
    this.onFrame = null;
    this.paused = false;

    // light: soft sky + one sun whose shadow box follows the column being drawn
    this.hemi = new THREE.HemisphereLight(0xffffff, 0x8d8a80, 1.6);
    this.sun = new THREE.DirectionalLight(0xffffff, 2.2);
    this.sun.castShadow = shadows;
    this.sun.shadow.mapSize.set(2048, 2048);
    Object.assign(this.sun.shadow.camera, { left: -2.5, right: 2.5, top: 2.5, bottom: -2.5, near: 0.5, far: 20 });
    this.sun.shadow.bias = -0.0004;
    this.sun.shadow.normalBias = 0.02;
    this.sunDir = new THREE.Vector3(-0.35, -0.55, 1).normalize();
    this.scene.add(this.hemi, this.sun, this.sun.target);
    for (const o of [this.hemi, this.sun]) o.layers.enableAll();

    // floor: a large plane with the shader grid (lit and shadowed like any MeshStandardMaterial)
    this.floor = new THREE.Mesh(new THREE.PlaneGeometry(400, 400), gridMaterial());
    this.floor.receiveShadow = true;
    this.floor.layers.enableAll();
    this.scene.add(this.floor);
    this.applyTheme();
    matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => this.applyTheme());

    this.input();
    this.resize();
    new ResizeObserver(() => this.resize()).observe(view);
    this.lastT = performance.now();
    (globalThis.__stages ??= []).push(this); // for tools/browser_check.py (orbit, columns)
    renderer.setAnimationLoop(() => this.frame());
  }

  applyTheme() {
    const col = (name, fb) => new THREE.Color(cssVar(name) || fb);
    const bg = col('--scene-bg', '#f4f4f1');
    this.scene.background = bg;
    // fog only far out: the floor near the characters keeps its contrast, the far floor melts into the background
    this.scene.fog = new THREE.Fog(bg, 22, 90);
    const u = this.floor.material.userData.uniforms;
    u.uA.value.copy(col('--scene-floor', '#dedcd5'));
    u.uB.value.copy(col('--scene-floor-2', '#d6d4cc'));
    u.uMajor.value.copy(col('--scene-grid', '#b5b3aa'));
    u.uMinor.value.copy(col('--scene-grid-minor', '#cbc9c1'));
  }

  /** a column's vertical field of view: the orbit's, widened for a narrow column just enough to keep MIN_SPAN m across */
  columnFov(w, H) {
    const o = this.orbit, need = (2 * Math.atan(MIN_SPAN / 2 / (o.distance * (w / H))) * 180) / Math.PI;
    return Math.max(o.fov, Math.min(MAX_FOV, need));
  }

  /** columns: [{title, color, paper, suffix}]; rebuilds the cameras and the titles (paper: the title links to that
   * baseline's paper, page.mjs PAPERS; suffix: plain text after it); objects keep their column index. */
  setColumns(cols) {
    if (cols.length > MAX_COLUMNS) throw new Error(`at most ${MAX_COLUMNS} columns`);
    for (const c of this.columns) { c.titleEl?.remove(); c.ruleEl?.remove(); }
    const old = this.columns;
    this.columns = cols.map((c, i) => {
      const camera = new THREE.PerspectiveCamera(this.orbit.fov, 1, 0.05, 200);
      camera.layers.set(0);
      camera.layers.enable(i + 1);
      const target = this.pending?.[i] ?? old[i]?.target ?? new THREE.Vector3(0, 0, 0);
      const look = old[i]?.look?.clone() ?? target.clone();
      const titleEl = cols.length > 1 && c.title ? Object.assign(document.createElement('div'), { className: 'coltitle' }) : null;
      if (titleEl) {
        titleEl.style.setProperty('--c', c.color || 'var(--ink)');
        titleEl.append(document.createElement('i'), c.paper ? paperLink(c.paper, c.title) : c.title, c.suffix ?? '');
        this.view.append(titleEl);
      }
      const ruleEl = i > 0 ? Object.assign(document.createElement('div'), { className: 'colrule' }) : null;
      if (ruleEl) this.view.append(ruleEl);
      return { ...c, camera, target, look, titleEl, ruleEl, x: 0, w: 1 };
    });
    this.pending = null;
    this.layout();
  }

  /** obj into column i (-1: all columns). Children inherit nothing from layers, so the whole subtree is set. */
  add(obj, i = -1) {
    obj.traverse((o) => { if (i < 0) o.layers.enableAll(); else o.layers.set(i + 1); });
    this.scene.add(obj);
    return obj;
  }

  remove(obj) { this.scene.remove(obj); }

  /** the camera of column i tracks `target` (a Vector3 the caller keeps updating). */
  follow(i, target) {
    if (this.columns[i]) this.columns[i].target = target;
    else (this.pending ??= {})[i] = target; // before setColumns(): applied when the column is created
  }

  /** index of the column under a client x (pointer events), or -1 */
  columnAt(clientX) {
    const x = clientX - this.view.getBoundingClientRect().left;
    return this.columns.findIndex((c) => x >= c.x && x < c.x + c.w);
  }

  /** the floor point (z = h) under a pointer event, in the column it falls in: {column, point: Vector3} or null */
  floorPoint(event, h = 0) {
    const i = this.columnAt(event.clientX), c = this.columns[i];
    if (!c) return null;
    const r = this.view.getBoundingClientRect();
    const ndc = new THREE.Vector2(((event.clientX - r.left - c.x) / c.w) * 2 - 1, -((event.clientY - r.top) / r.height) * 2 + 1);
    const ray = new THREE.Raycaster();
    ray.setFromCamera(ndc, c.camera);
    const p = new THREE.Vector3();
    return ray.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 0, 1), -h), p) ? { column: i, point: p } : null;
  }

  /** jump the cameras to their targets (after a reset / a new clip). */
  snap() { for (const c of this.columns) c.look.copy(c.target); }

  resize() {
    const w = this.view.clientWidth, h = this.view.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.layout();
  }

  layout() {
    const W = this.view.clientWidth, n = Math.max(1, this.columns.length);
    this.columns.forEach((c, i) => {
      c.x = Math.round((i * W) / n);
      c.w = Math.round(((i + 1) * W) / n) - c.x;
      if (c.titleEl) c.titleEl.style.left = `${c.x + c.w / 2}px`;
      if (c.ruleEl) c.ruleEl.style.left = `${c.x}px`;
    });
  }

  input() {
    const el = this.canvas, o = this.orbit;
    let drag = null;
    const pts = new Map();
    el.addEventListener('pointerdown', (e) => { el.setPointerCapture(e.pointerId); pts.set(e.pointerId, [e.clientX, e.clientY]); drag = { x: e.clientX, y: e.clientY, d: pinch() }; });
    el.addEventListener('pointermove', (e) => {
      if (!pts.has(e.pointerId)) return;
      pts.set(e.pointerId, [e.clientX, e.clientY]);
      if (pts.size === 2) { const d = pinch(); if (drag?.d) o.distance = clamp(o.distance * (drag.d / d), 1.2, 25); drag.d = d; return; }
      if (!drag) return;
      o.azimuth -= (e.clientX - drag.x) * 0.006;
      o.elevation = clamp(o.elevation + (e.clientY - drag.y) * 0.004, -0.05, 1.35);
      drag.x = e.clientX; drag.y = e.clientY;
    });
    const up = (e) => { pts.delete(e.pointerId); if (!pts.size) drag = null; };
    el.addEventListener('pointerup', up);
    el.addEventListener('pointercancel', up);
    el.addEventListener('wheel', (e) => { e.preventDefault(); o.distance = clamp(o.distance * Math.exp(e.deltaY * 0.001), 1.2, 25); }, { passive: false });
    function pinch() { if (pts.size < 2) return 0; const [a, b] = [...pts.values()]; return Math.hypot(a[0] - b[0], a[1] - b[1]); }
  }

  frame() {
    const now = performance.now(), dt = Math.min(0.1, (now - this.lastT) / 1000);
    this.lastT = now;
    this.onFrame?.(dt);
    const H = this.view.clientHeight, o = this.orbit;
    const k = this.mode === 'follow' ? 1 - Math.exp(-dt * 6) : 0;
    const off = new THREE.Vector3(Math.cos(o.elevation) * Math.cos(o.azimuth), Math.cos(o.elevation) * Math.sin(o.azimuth), Math.sin(o.elevation)).multiplyScalar(o.distance);
    const right = new THREE.Vector3(-off.y, off.x, 0).normalize(); // the camera's right on the floor (forward = -off)
    for (const c of this.columns) {
      let sx = 0, sy = 0; // a followed actor with its ragdoll beside: aim between the two
      for (const a of BESIDE.keys()) if (a.root === c.target) { sx = (right.x * BESIDE_M) / 2; sy = (right.y * BESIDE_M) / 2; break; }
      c.look.x += (c.target.x + sx - c.look.x) * k;
      c.look.y += (c.target.y + sy - c.look.y) * k;
      const cam = c.camera;
      this.setupCamera(c, H);
      const at = new THREE.Vector3(c.look.x, c.look.y, o.height);
      cam.position.copy(at).add(off);
      cam.lookAt(at);
      for (const r of BESIDE.values()) r.object.position.copy(right).multiplyScalar(BESIDE_M); // per column (one orbit: the same right)
      this.sun.position.copy(at).addScaledVector(this.sunDir, 8);
      this.sun.target.position.copy(at);
      this.sun.target.updateMatrixWorld();
      this.renderer.setViewport(c.x, 0, c.w, H);
      this.renderer.setScissor(c.x, 0, c.w, H);
      this.renderer.render(this.scene, cam);
    }
    if (!this.columns.length) {
      this.renderer.setScissor(0, 0, this.view.clientWidth, H);
      this.renderer.clear();
    }
  }

  /** a column camera's projection: aspect and field of view (columnFov) */
  setupCamera(c, H) {
    const cam = c.camera;
    cam.aspect = c.w / H;
    cam.fov = this.columnFov(c.w, H);
    cam.updateProjectionMatrix();
  }
}

const clamp = (x, a, b) => Math.max(a, Math.min(b, x));

/** MeshStandardMaterial whose albedo is the floor grid: a 1 m checker of uA / uB, 0.25 m lines in uMinor, 1 m lines in
 * uMajor; lines are ~1-2 px wide at any distance (fwidth) and fade out where their cells get smaller than a few pixels,
 * the checker flattens to its mean there (no moire toward the horizon) */
function gridMaterial() {
  const m = new THREE.MeshStandardMaterial({ roughness: 0.95, metalness: 0 });
  const u = { uA: { value: new THREE.Color() }, uB: { value: new THREE.Color() }, uMajor: { value: new THREE.Color() }, uMinor: { value: new THREE.Color() } };
  m.userData.uniforms = u;
  m.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, u);
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec2 vGrid;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvGrid = (modelMatrix * vec4(position, 1.0)).xy;');
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', `#include <common>
varying vec2 vGrid;
uniform vec3 uA, uB, uMajor, uMinor;
float gridLine(vec2 p, float halfWidth) {
  vec2 w = max(fwidth(p), vec2(1e-5));
  vec2 g = abs(fract(p - 0.5) - 0.5) / w;
  float line = 1.0 - smoothstep(halfWidth - 0.5, halfWidth + 0.5, min(g.x, g.y));
  return line * (1.0 - smoothstep(0.12, 0.4, max(w.x, w.y)));
}`)
      .replace('#include <color_fragment>', `#include <color_fragment>
{
  vec2 w = fwidth(vGrid);
  float checker = mod(floor(vGrid.x) + floor(vGrid.y), 2.0);
  vec3 c = mix(mix(uA, uB, checker), 0.5 * (uA + uB), smoothstep(0.05, 0.25, max(w.x, w.y)));
  c = mix(c, uMinor, gridLine(vGrid * 4.0, 0.55));
  c = mix(c, uMajor, gridLine(vGrid, 0.85));
  diffuseColor.rgb = c;
}`);
  };
  return m;
}
