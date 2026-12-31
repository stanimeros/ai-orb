// A small tiling 3D texture that drives everything: xyz = divergence-free curl noise, w = fbm.
// Baked once on the CPU from a seed, so every machine and every run sees the same turbulence.
import * as THREE from 'three';

export function mulberry32(a) {
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Tiling gradient noise with `period` cells, sampled on an n³ grid and added to `out`. */
function addNoise(out, n, period, gain, rand) {
  const grads = new Float32Array(period ** 3 * 3);
  for (let i = 0; i < grads.length; i += 3) {
    const z = rand() * 2 - 1, a = rand() * Math.PI * 2, r = Math.sqrt(1 - z * z);
    grads[i] = r * Math.cos(a); grads[i + 1] = r * Math.sin(a); grads[i + 2] = z;
  }
  const fade = (t) => t * t * t * (t * (t * 6 - 15) + 10);
  const scale = period / n;
  let o = 0;
  for (let z = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const px = x * scale, py = y * scale, pz = z * scale;
    const ix = px | 0, iy = py | 0, iz = pz | 0;
    const fx = px - ix, fy = py - iy, fz = pz - iz;
    const ux = fade(fx), uy = fade(fy), uz = fade(fz);
    let v = 0;
    for (let c = 0; c < 8; c++) {
      const cx = c & 1, cy = (c >> 1) & 1, cz = c >> 2;
      const g = 3 * (((ix + cx) % period) + period * (((iy + cy) % period) + period * ((iz + cz) % period)));
      v += (cx ? ux : 1 - ux) * (cy ? uy : 1 - uy) * (cz ? uz : 1 - uz) *
        (grads[g] * (fx - cx) + grads[g + 1] * (fy - cy) + grads[g + 2] * (fz - cz));
    }
    out[o++] += v * gain;
  }
}

export function makeFlowTexture(seed = 7, n = 64) {
  const rand = mulberry32(seed);
  const potential = [0, 1, 2].map(() => {
    const f = new Float32Array(n ** 3);
    addNoise(f, n, 4, 1, rand);
    addNoise(f, n, 9, 0.3, rand);
    return f;
  });
  const fbm = new Float32Array(n ** 3);
  [[4, 1], [8, 0.5], [16, 0.27]].forEach(([p, g]) => addNoise(fbm, n, p, g, rand));

  const data = new Uint16Array(n ** 3 * 4);
  const at = (x, y, z) => ((x + n) % n) + n * (((y + n) % n) + n * ((z + n) % n));
  const k = n / 8; // central difference in units of the coarsest noise cell
  const half = THREE.DataUtils.toHalfFloat;
  const [A, B, C] = potential;
  for (let z = 0, o = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++, o += 4) {
    const xp = at(x + 1, y, z), xm = at(x - 1, y, z), yp = at(x, y + 1, z), ym = at(x, y - 1, z);
    const zp = at(x, y, z + 1), zm = at(x, y, z - 1);
    data[o] = half(k * (C[yp] - C[ym] - B[zp] + B[zm]) * 0.5);
    data[o + 1] = half(k * (A[zp] - A[zm] - C[xp] + C[xm]) * 0.5);
    data[o + 2] = half(k * (B[xp] - B[xm] - A[yp] + A[ym]) * 0.5);
    data[o + 3] = half(fbm[at(x, y, z)] * 1.6);
  }
  const tex = new THREE.Data3DTexture(data, n, n, n);
  tex.type = THREE.HalfFloatType;
  tex.minFilter = tex.magFilter = THREE.LinearFilter;
  tex.wrapS = tex.wrapT = tex.wrapR = THREE.RepeatWrapping;
  tex.needsUpdate = true;
  return tex;
}
