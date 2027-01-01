// The one renderer behind both the simulator and the compositor.
// The orb is a unit sphere at the origin, +Y up, with a surface `floor` units below its centre.
import * as THREE from 'three';
import { makeFlowTexture, mulberry32 } from './flow.js';
import * as S from './shaders.js';

export const PALETTES = {
  ember: { cool: [1.0, 0.075, 0.02], warm: [1.0, 0.3, 0.05], hot: [1.0, 0.78, 0.45] },
  amber: { cool: [0.92, 0.15, 0.03],  warm: [1.0, 0.41, 0.08], hot: [1.0, 0.84, 0.53] },
  rose:  { cool: [0.6, 0.3, 0.27],  warm: [1.0, 0.56, 0.32], hot: [1.0, 0.89, 0.72] },
  gold:  { cool: [0.8, 0.24, 0.04],  warm: [1.0, 0.5, 0.12],  hot: [1.0, 0.88, 0.6] },
  arc:   { cool: [0.03, 0.2, 1.0],   warm: [0.06, 0.62, 1.0], hot: [1.0, 0.86, 0.62] },
  nova:  { cool: [0.36, 0.07, 1.0],  warm: [1.0, 0.24, 0.16], hot: [1.0, 0.8, 0.42] },
  void:  { cool: [0.32, 0.05, 1.0],  warm: [0.55, 0.18, 1.0], hot: [0.75, 0.85, 1.0] },
  toxic: { cool: [0.06, 0.6, 0.16],  warm: [0.3, 1.0, 0.12], hot: [0.85, 1.0, 0.6] },
};

const BLOOM_LEVELS = 7;
const MIX = [0.44, 0.38, 0.1, 0.01, 0.07]; // crust, strands, halo, embers, shockwave
const STRANDS = 900;
export const CAST = { size: 384, reach: 2.4 }; // the shadow picture: pixels, and orb radii from its middle to its edge

function grainGeometry(count, seed) {
  const rand = mulberry32(seed);
  const unit = () => {
    const z = rand() * 2 - 1, a = rand() * Math.PI * 2, r = Math.sqrt(1 - z * z);
    return [r * Math.cos(a), z, r * Math.sin(a)];
  };
  const strands = Array.from({ length: STRANDS }, unit);
  const R = new Float32Array(count * 4), H = new Float32Array(count * 4);
  for (let i = 0; i < count; i++) {
    let u = rand(), kind = 0;
    while (kind < 4 && u > MIX[kind]) u -= MIX[kind++];
    for (let k = 0; k < 4; k++) R[i * 4 + k] = rand();
    const s = (rand() * STRANDS) | 0;
    if (kind === 1) R[i * 4 + 3] = (s + 0.5) / STRANDS; // grains of a strand share its radius and heat
    H.set(kind === 1 ? strands[s] : unit(), i * 4);
    H[i * 4 + 3] = kind;
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('aRand', new THREE.BufferAttribute(R, 4));
  g.setAttribute('aHome', new THREE.BufferAttribute(H, 4));
  g.setDrawRange(0, count);
  return g;
}

export class Orb {
  constructor(renderer, { count = 480000, seed = 7, palette = 'ember' } = {}) {
    this.renderer = renderer;
    this.count = count;
    renderer.autoClear = false;
    const u = (value) => ({ value });
    this.u = {
      uFlow: u(makeFlowTexture(seed)),
      uTurb: u(0), uSpike: u(0), uHeat: u(0), uLight: u(0), uForm: u(0), uSpin: u(0), uFlowT: u(0),
      uSqueeze: u(0), uTendrils: u(0), uReach: u(0), uBody: u(1), uVeil: u(0), uBurstAge: u(-1), uFlash: u(0), uFloor: u(2), uDensity: u(1), uJitter: u(0),
      uAmbient: u(new THREE.Vector3(1, 1, 1)), uExposeAsh: u(0.03),
      uCool: u(new THREE.Vector3()), uWarm: u(new THREE.Vector3()), uHot: u(new THREE.Vector3()),
      uEye: u(new THREE.Vector3()), uFocal: u(1), uSide: u(0), uCast: u(0),
      uView: u(new THREE.Matrix4()), uProj: u(new THREE.Matrix4()),
      uInvProj: u(new THREE.Matrix4()), uInvView: u(new THREE.Matrix4()), uViewProj: u(new THREE.Matrix4()),
      uStage: u(0), uBloomGain: u(0.036), uSeed: u(0), uFlip: u(0), uShock: u(0),
      uTex: u(null), uBloom: u(null), uGlow: u(null), uTexel: u(new THREE.Vector2()), uGain: u(1),
    };
    this.setPalette(palette);

    const over = {
      transparent: true, depthTest: false, depthWrite: false, blending: THREE.CustomBlending,
      blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
      blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneMinusSrcAlphaFactor,
    };
    const add = { ...over, blendDst: THREE.OneFactor, blendDstAlpha: THREE.OneFactor };
    const off = { depthTest: false, depthWrite: false, blending: THREE.NoBlending };
    const make = (vertexShader, fragmentShader, state) => new THREE.RawShaderMaterial({
      glslVersion: THREE.GLSL3, uniforms: this.u, vertexShader, fragmentShader, ...state,
    });
    this.m = {
      grains: make(S.grainVertex, S.grainFragment, over),
      volume: make(S.quadVertex, S.volumeFragment, off),
      pile: make(S.grainVertex, S.grainFragment, add),
      cast: make(S.quadVertex, S.castFragment, off),
      over: make(S.quadVertex, S.copyFragment, over),
      add: make(S.quadVertex, S.copyFragment, add),
      down: make(S.quadVertex, S.downFragment, off),
      up: make(S.quadVertex, S.upFragment, add),
      final: make(S.quadVertex, S.finalFragment, off),
    };
    this.camera = new THREE.Camera();
    const tri = new THREE.BufferGeometry();
    tri.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3));
    this.quad = new THREE.Mesh(tri, this.m.final);
    this.grains = new THREE.Points(grainGeometry(count, seed), this.m.grains);
    this.quad.frustumCulled = this.grains.frustumCulled = false;
  }

  setPalette(name) {
    this.palette = name;
    for (const [key, uniform] of [['cool', 'uCool'], ['warm', 'uWarm'], ['hot', 'uHot']])
      this.u[uniform].value.fromArray(PALETTES[name][key]);
  }

  resize(w, h) {
    if (this.w === w && this.h === h) return;
    this.w = w; this.h = h;
    this.targets?.forEach((t) => t.dispose());
    const target = (tw, th, type = THREE.HalfFloatType) => new THREE.WebGLRenderTarget(
      Math.max(1, tw | 0), Math.max(1, th | 0), { type, depthBuffer: false });
    this.hdr = target(w, h);
    this.sum = target(w, h);
    this.vol = target(w / 2, h / 2);
    this.bloom = Array.from({ length: BLOOM_LEVELS }, (_, i) => target(w / 2 ** (i + 1), h / 2 ** (i + 1)));
    this.out = target(w, h, THREE.UnsignedByteType);
    this.targets = [this.hdr, this.sum, this.vol, this.out, ...this.bloom];
  }

  #pass(material, target, clear = false) {
    this.quad.material = material;
    this.renderer.setRenderTarget(target);
    if (clear) this.renderer.clear();
    this.renderer.render(this.quad, this.camera);
  }

  #params(p) {
    const u = this.u;
    u.uTurb.value = p.turb; u.uSpike.value = p.spike; u.uHeat.value = p.heat; u.uLight.value = p.light;
    u.uForm.value = p.form; u.uSpin.value = p.spin; u.uFlowT.value = p.flowT;
    u.uSqueeze.value = p.squeeze; u.uBurstAge.value = p.burstAge; u.uFlash.value = p.flash; u.uReach.value = p.reach;
    u.uShock.value = p.burstAge > 0 && p.burstAge < 4 ? 0.9 + 4 * (1 - Math.exp(-p.burstAge * 2.1)) : 0;
  }

  #camera(view, proj) {
    const u = this.u;
    u.uView.value.copy(view); u.uProj.value.copy(proj);
    u.uInvView.value.copy(view).invert(); u.uInvProj.value.copy(proj).invert();
    u.uViewProj.value.multiplyMatrices(proj, view);
    u.uEye.value.setFromMatrixPosition(u.uInvView.value);
    u.uFocal.value = proj.elements[5] * this.h / 2;
  }

  /** The shadow on the surface, lit from straight above, as RGBA bytes (any channel: 0 = full light, 255 = none). */
  cast({ params, view, proj }, pixels) {
    const { renderer, u } = this, { size, reach } = CAST;
    this.pile ??= new THREE.WebGLRenderTarget(size, size, { type: THREE.HalfFloatType, depthBuffer: false });
    this.shade ??= new THREE.WebGLRenderTarget(size, size, { type: THREE.UnsignedByteType, depthBuffer: false });
    this.#params(params);
    this.#camera(view, proj);
    renderer.setClearColor(0, 0);
    renderer.setRenderTarget(this.pile);
    renderer.clear();
    u.uCast.value = reach;
    this.grains.material = this.m.pile;
    renderer.render(this.grains, this.camera);
    this.grains.material = this.m.grains;
    u.uCast.value = 0;
    u.uTex.value = this.pile.texture; u.uTexel.value.set(1 / size, 1 / size);
    u.uGain.value = 0.11 * 480000 / this.count;
    this.#pass(this.m.cast, this.shade);
    renderer.readRenderTargetPixels(this.shade, 0, 0, size, size, pixels);
  }

  /**
   * samples: [{ params, view, proj }] averaged in linear light. One for live view, several for motion blur.
   * target: null draws to the canvas.
   */
  render(samples, { stage = false, flip = false, seed = 0, target = null } = {}) {
    const { renderer, u, m } = this;
    const many = samples.length > 1;
    renderer.setClearColor(0, 0);
    if (many) { renderer.setRenderTarget(this.sum); renderer.clear(); }
    samples.forEach(({ params, view, proj }, i) => {
      this.#params(params);
      this.#camera(view, proj);
      u.uJitter.value = (seed * 0.6180339 + i / samples.length) % 1;
      this.#pass(m.volume, this.vol);
      renderer.setRenderTarget(this.hdr);
      renderer.clear();
      u.uSide.value = 0;
      renderer.render(this.grains, this.camera);
      u.uTex.value = this.vol.texture; u.uGain.value = 1;
      this.#pass(m.over, this.hdr);
      u.uSide.value = 1;
      renderer.render(this.grains, this.camera);
      if (many) {
        u.uTex.value = this.hdr.texture; u.uGain.value = 1 / samples.length;
        this.#pass(m.add, this.sum);
      }
    });
    const source = many ? this.sum : this.hdr;

    let from = source;
    for (const level of this.bloom) {
      u.uTex.value = from.texture; u.uTexel.value.set(1 / from.width, 1 / from.height);
      this.#pass(m.down, level);
      from = level;
    }
    u.uGain.value = 1;
    for (let i = this.bloom.length - 1; i > 0; i--) {
      const s = this.bloom[i];
      u.uTex.value = s.texture; u.uTexel.value.set(0.5 / s.width, 0.5 / s.height);
      this.#pass(m.up, this.bloom[i - 1]);
    }
    u.uTex.value = source.texture; u.uBloom.value = this.bloom[0].texture; u.uGlow.value = this.bloom[2].texture;
    u.uStage.value = stage ? 1 : 0; u.uFlip.value = flip ? 1 : 0; u.uSeed.value = seed % 97;
    this.#pass(m.final, target);
  }
}
