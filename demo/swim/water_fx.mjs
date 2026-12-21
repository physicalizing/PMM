// Water rendering for the page (three.js, z-up world, still surface at z = level). One surface function feeds everything
// that shows the water -- the displaced mesh, its normals, the refraction, the reflection, the caustics:
//   surface(x, y, t) = heightfield (the swimmer's waves) + ambient chop (a fixed set of deep-water sine waves, WAVES_GLSL).
//  - heightfield: a GPU window (size m, res^2 texels) that follows the swimmer. R = height (m), G = height velocity per step,
//    B = the body's immersed thickness at the previous update (m), A = foam. Driven by the change of immersed thickness
//    (two orthographic depth passes of the body, from above and from below; water rises where the body newly takes volume
//    and falls where it leaves, weighted by how close the body's top is to the surface), plus stamps for hands breaking the
//    surface and spray landing. Foam: sources where the body works the surface, spreading and decaying.
//  - caustics: a grid on the surface, every vertex moved to where its refracted sun ray meets the pool floor; the light of
//    a grid cell is its area before / after (derivatives), accumulated additively. The floor and the body read the map
//    along the refracted sun direction.
//  - refraction: the scene below the surface, rendered by a camera with a wider frustum into an HDR target with depth. The
//    surface shader follows its refracted view ray to the depth found there (world space, so flat water already shows the
//    floor raised and compressed toward the horizon), attenuates by the path in water and adds in-scattered light.
//  - reflection: the analytic sky (gradient, clouds, sun) along the reflected ray, exactly; the parts of the scene above the
//    water (body) come from a mirrored-camera pass with coverage in alpha.
// Everything here is rendering only; the simulation worker is untouched.
import * as THREE from 'three';

const NA = 12, NB = 32; // stamps per update: surface crossings, spray landings
const NW = 12; // ambient waves
const BODY_LAYER = 1, REFR_LAYER = 2; // layers: what displaces water (immersion masks), what is refracted as a body
const OVERSCAN = 1.3; // the refraction camera's frustum relative to the main one: refracted rays land outside the view
const IOR = 1.0 / 1.333;

const NOISE_GLSL = `
  float hash(vec2 p) { // sine-free: sin() of large world coordinates is garbage on some drivers
    p = fract(p * vec2(0.3183099, 0.3678794)) + 0.1; p += dot(p, p.yx + 19.19); return fract(p.x * p.y * 95.4337); }
  float noise(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y); }
  float fbm(vec2 p) { float s = 0.0, a = 0.5; for (int i = 0; i < 4; i++) { s += a * noise(p); p = p * 2.03 + 17.1; a *= 0.5; } return s / 0.9375; }`;

// ambient chop: height and slope of NW sine waves (uWave: kx, ky, amplitude, omega). fp: the size the caller resolves
// (pixel footprint or grid spacing, metres) -- waves shorter than a few of those are left out instead of aliasing.
const WAVES_GLSL = `
  uniform vec4 uWave[${NW}]; uniform float uChop;
  vec3 ambient(vec2 p, float t, float fp) {
    vec3 s = vec3(0.0);
    for (int i = 0; i < ${NW}; i++) {
      vec4 w = uWave[i];
      float a = w.z * uChop * (1.0 - smoothstep(0.5, 1.5, fp * length(w.xy))), ph = dot(w.xy, p) - w.w * t;
      s += a * vec3(sin(ph), w.xy * cos(ph));
    }
    return s;
  }`;

// the sky: zenith-horizon gradient, soft clouds on a plane overhead, the sun's disc and glow (linear radiance)
const SKY_GLSL = `
  uniform float uSunGain; // the sun's disc and glow (1: a clear day; small: an overcast white studio)
  vec3 skyColor(vec3 d) {
    float z = max(d.z, 0.0);
    vec3 c = mix(uHorizon, uZenith, pow(z, 0.45));
    vec2 q = d.xy / (z + 0.15) * 0.8 + vec2(uTime * 0.006, uTime * 0.002);
    float cl = smoothstep(0.56, 0.85, fbm(q)) * smoothstep(0.0, 0.2, d.z);
    c = mix(c, vec3(1.0, 0.99, 0.97), cl * 0.85);
    c = mix(c, uHorizon * 0.9, smoothstep(0.0, 0.3, -d.z)); // below the horizon: haze
    float s = max(dot(d, uSun), 0.0);
    return c + uSunGain * vec3(1.0, 0.95, 0.85) * (pow(s, 3000.0) * 60.0 + pow(s, 200.0) * 1.5 + pow(s, 8.0) * 0.15);
  }`;

function makeWaves(n, seed = 11) { // wavelengths 3.2 m .. 0.17 m, directions all round, about the same steepness each
  let s = seed; const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647;
  return Array.from({ length: n }, (_, i) => {
    const lam = 3.2 * Math.pow(0.17 / 3.2, i / (n - 1)) * (0.9 + 0.2 * rnd()), k = (2 * Math.PI) / lam;
    const a = rnd() * 2 * Math.PI, slope = 0.03 * (0.7 + 0.6 * rnd());
    return new THREE.Vector4(k * Math.cos(a), k * Math.sin(a), slope / k, Math.sqrt(9.81 * k));
  });
}

export class WaterFX {
  constructor(renderer, scene, camera, { level, sunDir, size = 16, res = 512, maskRes = 256, refr = 1, refl = 0.5, cres = 1024, cseg = 384, wseg = 256, floor = 0, sky = true }) {
    Object.assign(this, { renderer, scene, camera, level, size, res, maskRes, refr, refl, cres, cseg, wseg, floor });
    this.texel = size / res;
    // the wave equation: alpha = c^2 dt^2 / dx^2 for c = 1.3 m/s at 60 Hz, never past the stability limit
    this.alpha = Math.min(0.45, ((1.3 / 60) / this.texel) ** 2);
    this.origin = new THREE.Vector2(-size / 2, -size / 2);
    this.prevOrigin = this.origin.clone();
    this.stampsA = []; this.stampsB = []; this.bodies = []; this.refracted = [];
    this.sunDir = sunDir.clone().normalize();
    const s = this.sunDir, lf = new THREE.Vector3(-s.x * IOR, -s.y * IOR, 0); // the sun's ray below flat water (Snell)
    lf.z = -Math.sqrt(1 - lf.x * lf.x - lf.y * lf.y);

    // ---------- shared uniforms (water, floor, body) ----------
    this.shared = {
      uTime: { value: 0 }, uLevel: { value: level }, uApparent: { value: 0 }, uDisp: { value: 0.0005 }, // uDisp: caustic dispersion, as a shift of red and blue in map uv
      tHeight: { value: null }, tCaustic: { value: null }, uWin: { value: new THREE.Vector4(0, 0, 1 / size, this.texel) },
      uSigma: { value: new THREE.Vector3(0.5, 0.11, 0.07) }, // extinction per metre, clear pool water with a little turbidity
      uSun: { value: this.sunDir }, uLf: { value: lf },
      uWave: { value: makeWaves(NW) }, uChop: { value: 0.6 },
    };

    // ---------- heightfield ping-pong ----------
    const mk = () => new THREE.WebGLRenderTarget(res, res, { type: THREE.HalfFloatType, format: THREE.RGBAFormat, depthBuffer: false,
      minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, wrapS: THREE.ClampToEdgeWrapping, wrapT: THREE.ClampToEdgeWrapping });
    this.hf = [mk(), mk()];
    this.hfIndex = 0;
    this.clearHeightfield();
    this.shared.tHeight.value = this.hf[0].texture;

    // ---------- immersion masks: orthographic depth from above and from below ----------
    const mkMask = () => {
      const rt = new THREE.WebGLRenderTarget(maskRes, maskRes, { depthBuffer: true, depthTexture: new THREE.DepthTexture(maskRes, maskRes, THREE.UnsignedIntType) });
      rt.depthTexture.minFilter = rt.depthTexture.magFilter = THREE.NearestFilter;
      return rt;
    };
    this.maskTop = mkMask(); this.maskBot = mkMask();
    this.topZ = level + 0.5; this.botZ = -0.3; this.maskRange = this.topZ - this.botZ;
    const half = size / 2;
    this.camTop = new THREE.OrthographicCamera(-half, half, half, -half, 0, this.maskRange);
    this.camBot = new THREE.OrthographicCamera(-half, half, half, -half, 0, this.maskRange);
    this.camTop.layers.set(BODY_LAYER); this.camBot.layers.set(BODY_LAYER);
    this.camTop.up.set(0, 1, 0); this.camBot.up.set(0, 1, 0);
    this.depthMat = new THREE.MeshDepthMaterial({ side: THREE.DoubleSide });

    // ---------- the update pass ----------
    this.fsCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this.fsScene = new THREE.Scene();
    this.updateMat = new THREE.ShaderMaterial({
      uniforms: {
        tPrev: { value: null }, tTop: { value: this.maskTop.depthTexture }, tBot: { value: this.maskBot.depthTexture },
        uOrigin: { value: this.origin }, uPrevOrigin: { value: this.prevOrigin }, uSize: { value: size }, uTexel: { value: this.texel },
        uLevel: this.shared.uLevel, uTopZ: { value: this.topZ }, uBotZ: { value: this.botZ }, uRange: { value: this.maskRange },
        uAlpha: { value: this.alpha }, uDamp: { value: 0.994 }, uFoamDecay: { value: 0.98 }, uVolK: { value: 0.16 },
        uStampA: { value: Array.from({ length: NA }, () => new THREE.Vector4()) }, uNA: { value: 0 },
        uStampB: { value: Array.from({ length: NB }, () => new THREE.Vector4()) }, uNB: { value: 0 },
        uRadA: { value: 0.16 }, uRadB: { value: 0.13 },
      },
      vertexShader: `varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`,
      fragmentShader: `
        precision highp float;
        uniform sampler2D tPrev, tTop, tBot;
        uniform vec2 uOrigin, uPrevOrigin; uniform float uSize, uTexel, uLevel, uTopZ, uBotZ, uRange, uAlpha, uDamp, uFoamDecay, uVolK, uRadA, uRadB;
        uniform vec4 uStampA[${NA}]; uniform int uNA; uniform vec4 uStampB[${NB}]; uniform int uNB;
        varying vec2 vUv;
        vec4 prev(vec2 world) { // the previous state at a world point (the window may have moved by whole texels)
          vec2 uv = (world - uPrevOrigin) / uSize;
          if (uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) return vec4(0.0);
          return texture2D(tPrev, uv);
        }
        // x: immersed thickness of the body over this texel (m); y: how much of that works the surface (1 where the body's
        // top is at or above the still surface, fading to 0 with 0.25 m of water over it)
        vec2 body(vec2 uv) {
          float dt = texture2D(tTop, uv).x, db = texture2D(tBot, vec2(1.0 - uv.x, uv.y)).x;
          if (dt >= 0.9999 || db >= 0.9999) return vec2(0.0);
          float zTop = uTopZ - dt * uRange, zBot = uBotZ + db * uRange;
          return vec2(clamp(min(zTop, uLevel) - zBot, 0.0, 0.5), 1.0 - smoothstep(0.0, 0.25, uLevel - zTop));
        }
        void main() {
          vec2 world = uOrigin + vUv * uSize;
          vec4 c = prev(world);
          float h = c.r, v = c.g, tPrev = c.b, foam = c.a;
          vec4 nb = prev(world + vec2(uTexel, 0.0)) + prev(world - vec2(uTexel, 0.0)) + prev(world + vec2(0.0, uTexel)) + prev(world - vec2(0.0, uTexel));
          v += (nb.r - 4.0 * h) * uAlpha;
          float rim = smoothstep(0.3, 0.5, distance(vUv, vec2(0.5))); // ripples fade with distance from the swimmer
          v *= mix(uDamp, 0.985, rim);
          h += v;
          vec2 e = vec2(1.0 / float(${res}), 0.0);
          vec2 b0 = body(vUv), b1 = body(vUv + e.xy), b2 = body(vUv - e.xy), b3 = body(vUv + e.yx), b4 = body(vUv - e.yx);
          float contact = (b0.x > 0.0 && b1.x * b2.x * b3.x * b4.x == 0.0) ? b0.y : 0.0; // the body's waterline
          // smoothed over two texels: a limb sweeping several texels per frame would otherwise leave texel-sharp steps
          vec2 b = (4.0 * b0 + 2.0 * (b1 + b2 + b3 + b4) + body(vUv + e.xx) + body(vUv - e.xx) + body(vUv + vec2(e.x, -e.x)) + body(vUv - vec2(e.x, -e.x))
                    + body(vUv + 2.0 * e.xy) + body(vUv - 2.0 * e.xy) + body(vUv + 2.0 * e.yx) + body(vUv - 2.0 * e.yx)) / 20.0;
          float t = b.x * b.y; // the volume that works the surface
          float dT = t - tPrev;
          h += clamp(uVolK * dT, -0.015, 0.015); // displaced water piles up where the body arrives, sinks where it leaves
          h = mix(h, nb.r * 0.25, 0.05); // kills two-texel waves, keeps the long ones
          float src = contact * 0.001 + max(abs(dT) - 0.03, 0.0) * 0.25;
          for (int i = 0; i < ${NA}; i++) { if (i >= uNA) break;
            float d = distance(world, uStampA[i].xy); if (d < uRadA) { float w = 0.5 + 0.5 * cos(3.14159 * d / uRadA); h += uStampA[i].z * w; src += uStampA[i].w * w; } }
          for (int i = 0; i < ${NB}; i++) { if (i >= uNB) break;
            float d = distance(world, uStampB[i].xy); if (d < uRadB) { float w = 0.5 + 0.5 * cos(3.14159 * d / uRadB); h += uStampB[i].z * w; src += uStampB[i].w * w; } }
          src += max(abs(v) - 0.02, 0.0) * 1.0; // fast surface motion whitens
          foam = mix(foam, nb.a * 0.25, 0.08); // foam spreads a little
          foam = min(foam * uFoamDecay + src, 1.0);
          float edge = smoothstep(0.0, 0.08, min(min(vUv.x, 1.0 - vUv.x), min(vUv.y, 1.0 - vUv.y)));
          float k = mix(0.9, 1.0, edge); // waves die at the window's rim instead of reflecting
          gl_FragColor = vec4(h * k, v * k, t, foam * edge);
        }`,
    });
    this.fsScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.updateMat));

    // ---------- caustics: the surface grid carried to the floor by the refracted sun ----------
    this.causticRT = new THREE.WebGLRenderTarget(cres, cres, { type: THREE.HalfFloatType, format: THREE.RGBAFormat, depthBuffer: false,
      minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, wrapS: THREE.ClampToEdgeWrapping, wrapT: THREE.ClampToEdgeWrapping });
    this.shared.tCaustic.value = this.causticRT.texture;
    this.causticMat = new THREE.ShaderMaterial({
      side: THREE.DoubleSide, depthTest: false, depthWrite: false, transparent: true,
      blending: THREE.CustomBlending, blendEquation: THREE.AddEquation, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor,
      uniforms: { ...this.shared, uGrid: { value: size / cseg } },
      vertexShader: `
        uniform sampler2D tHeight; uniform vec4 uWin; uniform float uTime, uLevel, uGrid; uniform vec3 uSun, uLf;
        varying vec2 vOld, vNew;
        ${WAVES_GLSL}
        void main() {
          vec2 uv = position.xy + 0.5, p = uWin.xy + uv / uWin.z;
          float tx = uWin.w * uWin.z, edge = smoothstep(0.0, 0.1, min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)));
          vec2 g = vec2(texture2D(tHeight, uv + vec2(tx, 0.0)).r - texture2D(tHeight, uv - vec2(tx, 0.0)).r,
                        texture2D(tHeight, uv + vec2(0.0, tx)).r - texture2D(tHeight, uv - vec2(0.0, tx)).r) / (2.0 * uWin.w);
          vec3 a = ambient(p, uTime, uGrid);
          float h = (texture2D(tHeight, uv).r + a.x) * edge;
          vec3 n = normalize(vec3(-(g + a.yz) * edge, 1.0));
          vec3 lr = refract(-uSun, n, ${IOR});
          vec2 shift = uLf.xy * (uLevel / -uLf.z); // flat water carries the grid by this much
          vOld = p + shift;
          vNew = p + lr.xy * ((uLevel + h) / -lr.z);
          gl_Position = vec4((vNew - shift - uWin.xy) * uWin.z * 2.0 - 1.0, 0.0, 1.0); // the map is indexed by the flat-water surface point
        }`,
      fragmentShader: `
        precision highp float;
        varying vec2 vOld, vNew;
        void main() {
          float a0 = length(dFdx(vOld)) * length(dFdy(vOld)), a1 = length(dFdx(vNew)) * length(dFdy(vNew));
          gl_FragColor = vec4(vec3(min(a0 / max(a1, 1e-8), 10.0)), 1.0);
        }`,
    });
    this.cScene = new THREE.Scene();
    const cMesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1, cseg, cseg), this.causticMat);
    cMesh.frustumCulled = false;
    this.cScene.add(cMesh);

    // ---------- refraction / reflection targets ----------
    // Seen through the surface: the floor (true geometry; the surface shader intersects the refracted ray with the floor plane
    // exactly) and the body (drawn where it appears through flat water, apparentChunk; the shader adds the waves' wobble).
    this.refrRT = new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, samples: 4 });
    this.bodyRT = new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, samples: 4, depthTexture: new THREE.DepthTexture(4, 4, THREE.FloatType) });
    this.bodyRT.depthTexture.minFilter = this.bodyRT.depthTexture.magFilter = THREE.NearestFilter;
    scene.traverse((o) => { if (o.isLight) o.layers.enable(REFR_LAYER); }); // the body pass selects by layer; it still needs the lights
    // the frame's shadow map is rendered by a camera that sees nothing, with every caster in place (the passes hide some)
    this.nullRT = new THREE.WebGLRenderTarget(1, 1);
    this.nullCam = new THREE.PerspectiveCamera(10, 1, 0.1, 1);
    this.nullCam.position.set(0, 0, -1000); this.nullCam.updateMatrixWorld(); // below the floor, looking down
    this.refrCam = new THREE.PerspectiveCamera();
    this.reflRT = refl > 0 ? new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, samples: 4 }) : null;
    this.mirror = new THREE.PerspectiveCamera();
    this.margin = 0.12; // the surface moves by less than this
    this.clipBelow = new THREE.Plane(new THREE.Vector3(0, 0, -1), level + this.margin); // keeps z <= level + margin
    this.clipAbove = new THREE.Plane(new THREE.Vector3(0, 0, 1), -(level - this.margin)); // keeps z >= level - margin
    this.rtW = 0; this.rtH = 0;

    // ---------- the surface and the sky it reflects (the same analytic sky as background dome and in the shader) ----------
    this.skyUniforms = { uZenith: { value: new THREE.Color(0.09, 0.27, 0.66) }, uHorizon: { value: new THREE.Color(0.48, 0.67, 0.9) }, uSun: this.shared.uSun, uTime: this.shared.uTime, uSunGain: { value: 1 } };
    this.material = this.makeMaterial();
    if (sky) {
      this.sky = new THREE.Mesh(new THREE.SphereGeometry(120, 32, 16), new THREE.ShaderMaterial({
        side: THREE.BackSide, depthWrite: false, uniforms: this.skyUniforms,
        vertexShader: `varying vec3 vWorld; void main() { vWorld = (modelMatrix * vec4(position, 1.0)).xyz; gl_Position = projectionMatrix * viewMatrix * vec4(vWorld, 1.0); }`,
        fragmentShader: `uniform vec3 uZenith, uHorizon, uSun; uniform float uTime; varying vec3 vWorld;
          ${NOISE_GLSL}
          ${SKY_GLSL}
          void main() { vec3 d = normalize(vWorld - cameraPosition); gl_FragColor = vec4(skyColor(d), 1.0);
            #include <tonemapping_fragment>
            #include <colorspace_fragment>
          }`,
      }));
      this.sky.frustumCulled = false;
      scene.add(this.sky);
    }
  }

  // The surface mesh: a square grid over the heightfield window (wseg cells, a whole number of texels each, so vertices
  // always sit on the same texels) continued by a few widening rings to the horizon. update() keeps it on the window.
  makeSurface() {
    const { size, wseg } = this, c = [];
    for (let i = 0; i <= wseg; i++) c.push(-size / 2 + (size * i) / wseg);
    for (let i = 1, r = size / 2; i <= 12; i++) { r *= 1.3; c.push(r); c.unshift(-r); }
    const n = c.length, pos = new Float32Array(3 * n * n), idx = new Uint32Array(6 * (n - 1) * (n - 1));
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) pos.set([c[i], c[j], 0], 3 * (j * n + i));
    for (let j = 0, o = 0; j < n - 1; j++) for (let i = 0; i < n - 1; i++, o += 6) {
      const a = j * n + i;
      idx.set([a, a + 1, a + n, a + 1, a + n + 1, a + n], o);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setIndex(new THREE.BufferAttribute(idx, 1));
    this.surface = new THREE.Mesh(g, this.material);
    this.surface.frustumCulled = false;
    this.material.uniforms.uGrid.value = size / wseg;
    return this.surface;
  }

  // Meshes that displace water (bones, muscles) are on the body layer as well as the default one.
  // A part of the swimmer: refracted through the surface (its material needs apparentDecl/apparentChunk); mask: it also
  // displaces water (immersion masks of the heightfield).
  addBody(obj, mask = true) {
    obj.layers.enable(REFR_LAYER); this.refracted.push(obj);
    if (mask) obj.layers.enable(BODY_LAYER);
    if (!obj.isInstancedMesh) this.bodies.push(obj);
  }

  // Draw calls saved in the water passes: body meshes wholly on the other side of the surface are skipped.
  cull(side) { // +1: keep what reaches above the surface, -1: what reaches below, 0: restore
    const { level, margin } = this;
    for (const o of this.bodies) {
      if (side === 0) { o.visible = o.userData.fxVisible; continue; }
      o.userData.fxVisible = o.visible;
      const bs = o.geometry.boundingSphere || (o.geometry.computeBoundingSphere(), o.geometry.boundingSphere);
      const z = sph.copy(bs).applyMatrix4(o.matrixWorld).center.z;
      if (side > 0 ? z + sph.radius < level - margin : z - sph.radius > level + margin) o.visible = false;
    }
  }

  // Stamps for the next update: a hand or foot breaking the surface (A) or spray landing (B). amp: height change in metres
  // (negative pushes the surface down), foam: whiteness added.
  stampA(x, y, amp, foam) { if (this.stampsA.length < NA) this.stampsA.push([x, y, amp, foam]); }
  stampB(x, y, amp, foam) { if (this.stampsB.length < NB) this.stampsB.push([x, y, amp, foam]); }

  clearHeightfield() { // a fresh target holds whatever was in memory; start flat, no foam
    const { renderer } = this, c = renderer.getClearColor(new THREE.Color()), a = renderer.getClearAlpha();
    renderer.setClearColor(0x000000, 0);
    for (const rt of this.hf) { renderer.setRenderTarget(rt); renderer.clear(); }
    renderer.setRenderTarget(null);
    renderer.setClearColor(c, a);
  }

  /** An empty pool: no surface, no passes, nothing tinted or refracted (the level the shaders see is far below the floor). */
  setDry(dry) {
    this.dry = dry;
    this.shared.uLevel.value = dry ? -1e3 : this.level;
    if (this.surface) this.surface.visible = !dry;
  }

  setLevel(level) {
    this.level = level; this.shared.uLevel.value = this.dry ? -1e3 : level;
    this.topZ = level + 0.5; this.maskRange = this.topZ - this.botZ;
    this.updateMat.uniforms.uTopZ.value = this.topZ; this.updateMat.uniforms.uRange.value = this.maskRange;
    this.camTop.far = this.camBot.far = this.maskRange; this.camTop.updateProjectionMatrix(); this.camBot.updateProjectionMatrix();
    this.clipBelow.constant = level + this.margin; this.clipAbove.constant = -(level - this.margin);
  }

  // Heightfield step: moves the window to the swimmer (whole grid cells), renders the immersion masks, runs the wave
  // equation (substeps for slow frames), consumes the stamps; then the caustic map of the new surface.
  update(dt, center) {
    if (this.dry) return;
    const { renderer, scene, size } = this, cell = size / this.wseg;
    this.prevOrigin.copy(this.origin);
    this.origin.set(Math.floor((center.x - size / 2) / cell) * cell, Math.floor((center.y - size / 2) / cell) * cell);
    this.shared.uWin.value.set(this.origin.x, this.origin.y, 1 / size, this.texel);
    const cx = this.origin.x + size / 2, cy = this.origin.y + size / 2;
    if (this.surface) this.surface.position.set(cx, cy, 0);
    this.camTop.position.set(cx, cy, this.topZ); this.camTop.lookAt(cx, cy, this.botZ);
    this.camBot.position.set(cx, cy, this.botZ); this.camBot.lookAt(cx, cy, this.topZ);
    // masks: depth of the body only, no shadows, no background
    const bg = scene.background, fog = scene.fog, shadows = renderer.shadowMap.needsUpdate;
    const clear = renderer.getClearColor(new THREE.Color()), clearA = renderer.getClearAlpha();
    scene.background = null; scene.fog = null; renderer.shadowMap.needsUpdate = false;
    scene.overrideMaterial = this.depthMat;
    for (const [rt, cam] of [[this.maskTop, this.camTop], [this.maskBot, this.camBot]]) {
      renderer.setRenderTarget(rt); renderer.clear(); renderer.render(scene, cam);
    }
    scene.overrideMaterial = null;
    scene.background = bg; scene.fog = fog; renderer.shadowMap.needsUpdate = shadows;
    // wave equation
    const u = this.updateMat.uniforms;
    u.uNA.value = this.stampsA.length; this.stampsA.forEach((s, i) => u.uStampA.value[i].set(...s));
    u.uNB.value = this.stampsB.length; this.stampsB.forEach((s, i) => u.uStampB.value[i].set(...s));
    this.stampsA.length = 0; this.stampsB.length = 0;
    const steps = Math.max(1, Math.min(6, Math.round(dt * 60))); // 60 Hz wave steps; slow frames catch up, within reason
    for (let s = 0; s < steps; s++) {
      const src = this.hf[this.hfIndex], dst = this.hf[1 - this.hfIndex];
      u.tPrev.value = src.texture;
      renderer.setRenderTarget(dst); renderer.render(this.fsScene, this.fsCamera);
      this.hfIndex = 1 - this.hfIndex;
      u.uNA.value = 0; u.uNB.value = 0; this.prevOrigin.copy(this.origin); // later substeps: same window, no new stamps
    }
    this.shared.tHeight.value = this.hf[this.hfIndex].texture;
    // caustics
    renderer.setClearColor(0x000000, 1);
    renderer.setRenderTarget(this.causticRT); renderer.clear(); renderer.render(this.cScene, this.fsCamera);
    renderer.setClearColor(clear, clearA);
    renderer.setRenderTarget(null);
  }

  // The frame's shadow map, then the refraction and reflection passes for this frame's camera. Call after update() and
  // before the main render (which must not update the shadow map again).
  prepass(hidden) {
    const { renderer, scene, camera, surface } = this;
    const w = renderer.domElement.width, h = renderer.domElement.height;
    if (w !== this.rtW || h !== this.rtH) {
      this.rtW = w; this.rtH = h;
      for (const rt of [this.refrRT, this.bodyRT]) rt.setSize(Math.max(2, Math.round(w * this.refr)), Math.max(2, Math.round(h * this.refr)));
      if (this.reflRT) this.reflRT.setSize(Math.max(2, Math.round(w * this.refl)), Math.max(2, Math.round(h * this.refl)));
    }
    const mu = this.material.uniforms;
    mu.uAbove.value = camera.position.z > this.level + this.margin ? 1 : 0;
    if (this.sky) this.sky.position.copy(camera.position);
    surface.visible = false;
    for (const o of hidden) o.visible = false;
    if (this.sky) this.sky.visible = false;
    const restore = () => {
      surface.visible = !this.dry;
      for (const o of hidden) o.visible = true;
      if (this.sky) this.sky.visible = true;
      renderer.setRenderTarget(null);
    };
    if (renderer.shadowMap.enabled) {
      renderer.shadowMap.needsUpdate = true;
      renderer.setRenderTarget(this.nullRT); renderer.render(scene, this.nullCam);
    }
    if (this.dry || !mu.uAbove.value) return restore(); // no water; or under water: the surface falls back to a plain translucent sheet
    const fog = scene.fog, fogNear = fog ? fog.near : 0, fogFar = fog ? fog.far : 0;
    if (fog) { fog.near = 1e5; fog.far = 2e5; } // no air haze on what is seen through or in the water
    const clear = renderer.getClearColor(new THREE.Color()), clearA = renderer.getClearAlpha();
    // below the surface: the main camera's pose, a wider frustum
    const rc = this.refrCam;
    rc.position.copy(camera.position); rc.quaternion.copy(camera.quaternion); rc.updateMatrixWorld();
    rc.projectionMatrix.copy(camera.projectionMatrix);
    rc.projectionMatrix.elements[0] /= OVERSCAN; rc.projectionMatrix.elements[5] /= OVERSCAN;
    rc.projectionMatrixInverse.copy(rc.projectionMatrix).invert();
    mu.uRefrVP.value.multiplyMatrices(rc.projectionMatrix, rc.matrixWorldInverse);
    mu.uRefrInvVP.value.copy(mu.uRefrVP.value).invert();
    renderer.clippingPlanes = [this.clipBelow];
    // the body alone, at its apparent position, coverage in alpha
    this.shared.uApparent.value = 1;
    rc.layers.set(REFR_LAYER);
    renderer.setClearColor(0x000000, 0);
    this.cull(-1);
    renderer.setRenderTarget(this.bodyRT); renderer.clear(); renderer.render(scene, rc);
    this.cull(0);
    renderer.setClearColor(clear, clearA);
    this.shared.uApparent.value = 0;
    rc.layers.set(0);
    // everything else under water (the floor with the body's shadow on it)
    for (const o of this.refracted) { o.userData.fxShown = o.visible; o.visible = false; }
    renderer.setRenderTarget(this.refrRT); renderer.clear(); renderer.render(scene, rc);
    for (const o of this.refracted) o.visible = o.userData.fxShown;
    // above the surface, from the mirrored camera: only the objects, coverage in alpha (the sky is analytic)
    if (this.reflRT) {
      const m = this.mirror, L = this.level;
      camera.getWorldDirection(fwd);
      m.position.set(camera.position.x, camera.position.y, 2 * L - camera.position.z);
      tgt.set(camera.position.x + fwd.x, camera.position.y + fwd.y, 2 * L - (camera.position.z + fwd.z));
      up.set(0, 1, 0).applyQuaternion(camera.quaternion); up.z = -up.z;
      m.up.copy(up); m.lookAt(tgt);
      m.near = camera.near; m.far = camera.far; m.aspect = camera.aspect; m.fov = camera.fov;
      m.updateProjectionMatrix(); m.updateMatrixWorld();
      mu.uReflVP.value.multiplyMatrices(m.projectionMatrix, m.matrixWorldInverse);
      renderer.clippingPlanes = [this.clipAbove];
      renderer.setClearColor(0x000000, 0);
      this.cull(1);
      renderer.setRenderTarget(this.reflRT); renderer.clear(); renderer.render(scene, m);
      this.cull(0);
      renderer.setClearColor(clear, clearA);
    }
    renderer.clippingPlanes = [];
    if (fog) { fog.near = fogNear; fog.far = fogFar; }
    restore();
  }

  makeMaterial() {
    const hasRefl = !!this.reflRT;
    return new THREE.ShaderMaterial({
      transparent: true, depthWrite: true, side: THREE.DoubleSide,
      uniforms: {
        ...this.shared, uGrid: { value: this.size / this.wseg },
        uRefrVP: { value: new THREE.Matrix4() }, uRefrInvVP: { value: new THREE.Matrix4() }, uReflVP: { value: new THREE.Matrix4() },
        tRefr: { value: this.refrRT.texture }, tBody: { value: this.bodyRT.texture }, tBodyDepth: { value: this.bodyRT.depthTexture }, tRefl: { value: hasRefl ? this.reflRT.texture : null },
        uAbove: { value: 1 }, uDbg: { value: new THREE.Vector4(1, 1, 1, 1) }, // debug: foam, chop, (unused), reflection on/off
        uScatter: { value: new THREE.Color(0.01, 0.22, 0.38) }, uSigmaS: { value: 0.2 }, // in-scattered light: colour at depth, build-up per metre
        uDeep: { value: new THREE.Color(0x0f5f80) }, uShallow: { value: new THREE.Color(0x4fb6cc) },
        uZenith: this.skyUniforms.uZenith, uHorizon: this.skyUniforms.uHorizon, uSunGain: this.skyUniforms.uSunGain, uHaze: { value: new THREE.Vector2(40, 180) },
        // for section views (stills): uCut drops the surface on one side of a vertical plane (xy: unit normal towards the dropped
        // side, z: on/off, w: the plane's offset), uUnder is the sheet seen from below (its opacity; it fades out between two distances)
        uCut: { value: new THREE.Vector4(0, 0, 0, 0) }, uUnder: { value: new THREE.Vector3(0.55, 1e5, 2e5) },
      },
      vertexShader: `
        uniform sampler2D tHeight; uniform vec4 uWin; uniform float uTime, uLevel, uGrid;
        varying vec3 vWorld;
        ${WAVES_GLSL}
        void main() {
          vec4 w = modelMatrix * vec4(position, 1.0);
          vec2 uvW = (w.xy - uWin.xy) * uWin.z;
          float win = smoothstep(0.0, 0.1, min(min(uvW.x, 1.0 - uvW.x), min(uvW.y, 1.0 - uvW.y)));
          w.z = uLevel;
          if (win > 0.0) w.z += (texture2D(tHeight, uvW).r + ambient(w.xy, uTime, uGrid).x) * win;
          vWorld = w.xyz;
          gl_Position = projectionMatrix * viewMatrix * w;
        }`,
      fragmentShader: `
        precision highp float;
        uniform float uTime, uLevel, uAbove, uSigmaS; uniform vec3 uSun, uSigma, uScatter, uDeep, uShallow, uZenith, uHorizon; uniform vec4 uDbg, uCut; uniform vec2 uHaze; uniform vec3 uUnder;
        uniform mat4 uRefrVP, uRefrInvVP, uReflVP; uniform vec4 uWin;
        uniform sampler2D tHeight, tRefr, tBody, tBodyDepth, tRefl;
        varying vec3 vWorld;
        ${NOISE_GLSL}
        ${WAVES_GLSL}
        ${SKY_GLSL}
        float cells(vec2 p) { // distance to the nearest point of a jittered grid: 0 at the points, about 0.7 between them
          vec2 i = floor(p), f = fract(p); float d = 2.0;
          for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
            vec2 o = vec2(float(x), float(y)), q = o + vec2(hash(i + o), hash(i + o + 31.7)) - f; d = min(d, dot(q, q)); }
          return sqrt(d);
        }
        vec2 projR(vec3 q) { vec4 c = uRefrVP * vec4(q, 1.0); return c.xy / c.w * 0.5 + 0.5; } // uv in the refraction targets
        float bodyPath(vec2 uv) { // metres of water in front of the body the body target shows at uv; -1: none there
          float d = texture2D(tBodyDepth, uv).x;
          if (d >= 1.0) return -1.0;
          vec4 a = uRefrInvVP * vec4(vec3(uv, d) * 2.0 - 1.0, 1.0);
          vec3 dir = a.xyz / a.w - cameraPosition; // to its apparent position: the straight ray, as long as the bent one
          return length(dir) * max(1.0 - (cameraPosition.z - vWorld.z) / max(-dir.z, 1e-4), 0.0); }
        void main() {
          if (uCut.z > 0.5 && dot(vWorld.xy, uCut.xy) > uCut.w) discard;
          vec2 uvW = (vWorld.xy - uWin.xy) * uWin.z;
          float win = smoothstep(0.0, 0.1, min(min(uvW.x, 1.0 - uvW.x), min(uvW.y, 1.0 - uvW.y)));
          vec2 g = vec2(0.0); float foam = 0.0;
          if (win > 0.0) {
            float tx = uWin.w * uWin.z; // one texel in uv
            g = vec2(texture2D(tHeight, uvW + vec2(tx, 0.0)).r - texture2D(tHeight, uvW - vec2(tx, 0.0)).r,
                     texture2D(tHeight, uvW + vec2(0.0, tx)).r - texture2D(tHeight, uvW - vec2(0.0, tx)).r) / (2.0 * uWin.w) * win;
            g *= min(1.0, 0.6 / max(length(g), 1e-5)); // a heightfield cannot show a breaking face; steeper only reads as a dark hole
            foam = texture2D(tHeight, uvW).a * win;
          }
          float fp = sqrt(length(dFdx(vWorld.xy)) * length(dFdy(vWorld.xy))); // pixel footprint on the surface, metres
          vec3 n = normalize(vec3(-g - uDbg.y * ambient(vWorld.xy, uTime, fp).yz, 1.0));
          vec3 v = normalize(cameraPosition - vWorld);
          float dist = length(cameraPosition - vWorld);
          if (uAbove < 0.5) { // camera under water: a plain translucent sheet seen from below
            float cosv = max(dot(-n, v), 0.0);
            gl_FragColor = vec4(mix(uShallow, uDeep, clamp(1.0 - cosv, 0.0, 1.0)), uUnder.x * (1.0 - smoothstep(uUnder.y, uUnder.z, dist)));
            #include <tonemapping_fragment>
            #include <colorspace_fragment>
            return;
          }
          float cosv = max(dot(n, v), 0.02), F = 0.02 + 0.98 * pow(1.0 - cosv, 5.0);
          // refraction. The floor: where the refracted ray meets its plane, looked up in the floor target.
          vec3 t = refract(-v, n, ${IOR});
          float sF = (vWorld.z - ${this.floor.toFixed(3)}) / max(-t.z, 0.15);
          vec3 water = texture2D(tRefr, clamp(projR(vWorld + t * sF), 0.001, 0.999)).rgb * exp(-uSigma * sF) + uScatter * (1.0 - exp(-uSigmaS * sF));
          // The body: its target already shows it where flat water would; the waves shift that by the difference between
          // this ray and the flat-water ray, times the body's depth. One depth for the whole body (it swims within half a
          // metre of the surface): a per-pixel depth makes the shift discontinuous at every limb edge, which shows as speckle.
          vec3 t0 = refract(-v, vec3(0.0, 0.0, 1.0), ${IOR});
          vec2 k = t.xy / max(-t.z, 0.15) - t0.xy / max(-t0.z, 0.15); // horizontal shift per metre of depth
          vec2 sh = k * 0.25; sh *= min(1.0, 0.25 / max(length(sh), 1e-5));
          vec2 uvB = projR(vWorld + vec3(sh, 0.0));
          vec4 bodyC = texture2D(tBody, uvB);
          if (bodyC.a > 0.003) {
            float lq = bodyPath(uvB); if (lq < 0.0) lq = 0.3; // the water in front of it only tints it
            water = water * (1.0 - bodyC.a) + bodyC.rgb * exp(-uSigma * lq) + bodyC.a * uScatter * (1.0 - exp(-uSigmaS * lq));
          }
          // reflection: the sky along the mirrored ray, covered by whatever the mirrored pass saw there
          vec3 r = reflect(-v, n); r.z = abs(r.z);
          vec3 refl = skyColor(r);
          ${hasRefl ? `
          vec4 rq = uReflVP * vec4(vWorld + r * 0.6, 1.0);
          vec4 rc = texture2D(tRefl, clamp(rq.xy / rq.w * 0.5 + 0.5, 0.001, 0.999));
          refl = refl * (1.0 - rc.a) + rc.rgb;` : ''}
          vec3 col = mix(water, refl, F * uDbg.w);
          // foam: a lace of bubbles that opens up as it decays, lit by sun and sky
          if (foam > 0.01) {
            float lit = 0.55 + 0.6 * max(dot(n, uSun), 0.0);
            col = mix(col, vec3(0.7, 0.88, 0.9) * lit, 0.4 * smoothstep(0.05, 0.7, foam) * uDbg.x); // aerated water under it: milky
            vec2 fpos = vWorld.xy + vec2(uTime * 0.02, 0.0);
            float c = 0.55 * cells(fpos * 19.0) + 0.45 * cells(fpos * 47.0 + 7.3);
            float thr = 0.62 * (1.0 - 0.85 * foam);
            float lace = mix(smoothstep(thr, thr + 0.25, c), smoothstep(0.2, 0.8, foam), smoothstep(0.4, 1.6, fp * 47.0)); // from afar: its mean
            col = mix(col, vec3(0.93, 0.96, 0.97) * lit, lace * smoothstep(0.01, 0.15, foam) * (0.3 + 0.5 * foam) * uDbg.x);
          }
          col = mix(col, uHorizon * 0.95, 0.85 * smoothstep(uHaze.x, uHaze.y, dist)); // haze toward the horizon
          gl_FragColor = vec4(col, 1.0);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }`,
    });
  }

  // What the pool floor, the lane lines and the body add to their standard materials: the declarations, and the chunk that
  // attenuates the light by the water above and (caustics) modulates it by the caustic map read along the refracted sun ray.
  // Vertex side of a body material (after vWorld is known): during the body pass (uApparent) a vertex under water moves to
  // where the camera sees it through a flat surface at the local water height. S is the point of the surface where the
  // camera's ray bends toward the vertex (Snell, safeguarded Newton on the horizontal distance); the vertex is drawn on that
  // ray, as far behind S as it really is.
  static apparentDecl = `uniform float uApparent, uLevel; uniform sampler2D tHeight; uniform vec4 uWin;`;
  static apparentChunk = `
      if (uApparent > 0.5) {
        float zs = uLevel + texture2D(tHeight, (vWorld.xy - uWin.xy) * uWin.z).r;
        float dp = zs - vWorld.z, hc = cameraPosition.z - zs;
        if (dp > 0.0 && hc > 0.0) {
          vec2 dxy = vWorld.xy - cameraPosition.xy;
          float R = length(dxy), x = R * hc / (hc + 0.75 * dp), lo = 0.0, hi = R;
          for (int i = 0; i < 5; i++) {
            float q = R - x, a = inversesqrt(x * x + hc * hc), b = inversesqrt(q * q + dp * dp);
            float f = x * a - 1.333 * q * b; // sin(incidence) - n sin(refraction)
            if (f > 0.0) hi = x; else lo = x;
            x -= f / (hc * hc * a * a * a + 1.333 * dp * dp * b * b * b);
            if (x <= lo || x >= hi) x = 0.5 * (lo + hi);
          }
          vec3 sp = vec3(cameraPosition.xy + dxy * (x / max(R, 1e-6)), zs);
          gl_Position = projectionMatrix * viewMatrix * vec4(sp + normalize(sp - cameraPosition) * distance(vWorld, sp), 1.0);
        }
      }`;
  static underwaterDecl = `uniform float uTime, uLevel, uDisp; uniform vec3 uSigma, uLf; uniform vec4 uWin; uniform sampler2D tCaustic;`;
  static underwaterChunk(caustics) { // caustics: false, true, or how much of their contrast shows (0..1)
    const k = Number(caustics);
    return `
      float depth = uLevel - vWorld.z;
      if (depth > 0.0) {
        vec3 light = 0.85 * exp(-uSigma * depth);
        ${caustics ? `
        vec2 uvC = (vWorld.xy + uLf.xy * (depth / uLf.z) - uWin.xy) * uWin.z; // where this point's sun ray left the surface
        vec2 ab = normalize(uLf.xy + 1e-5) * uDisp; // dispersion: red and blue focus a little apart
        vec3 ca = vec3(texture2D(tCaustic, uvC - ab).r, texture2D(tCaustic, uvC).r, texture2D(tCaustic, uvC + ab).r);
        ca = mix(vec3(1.0), ca, smoothstep(0.0, 0.6, depth / uLevel)); // right under the surface nothing has focused yet
        light *= ${k === 1 ? '0.4 + 0.6 * ca' : `mix(vec3(1.0), 0.4 + 0.6 * ca, ${k.toFixed(3)})`}; // sky light does not focus` : ''}
        gl_FragColor.rgb *= light;
      }`;
  }
}
const fwd = new THREE.Vector3(), tgt = new THREE.Vector3(), up = new THREE.Vector3(), sph = new THREE.Sphere();
