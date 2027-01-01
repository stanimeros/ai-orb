// Driven by the Python compositor: one call per video frame, pixels go back over a local POST.
import { Matrix4, Vector3 } from 'three';
import { CAST } from './orb.js';
import { Director, parseTimeline } from './director.js';

export function run(orb, canvas) {
  document.getElementById('hud').remove();
  let director, pixels;
  const shade = new Uint8Array(CAST.size ** 2 * 4);
  const gl = orb.renderer.getContext();
  const info = gl.getExtension('WEBGL_debug_renderer_info');

  window.orbSetup = ({ width, height, timeline, sound, floor, ambient, ash, bloom, tendrils, body, shape }) => {
    director = new Director(parseTimeline(timeline), sound);
    orb.resize(width, height);
    orb.u.uTendrils.value = tendrils;
    orb.u.uBody.value = body;
    orb.u.uVeil.value = { orb: 0, veil: 1, threads: 2 }[shape];
    orb.u.uFloor.value = floor;
    orb.u.uAmbient.value.copy(new Vector3(...ambient));
    orb.u.uExposeAsh.value = ash;
    orb.u.uBloomGain.value *= bloom;
    pixels = new Uint8Array(width * height * 4);
    window.orbCast = CAST;
    return gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER);
  };

  /** samples: [{ t, view, proj }], matrices row-major. Returns the light the orb gives off. */
  window.orbFrame = async (index, samples) => {
    const list = samples.map(({ t, view, proj }) => ({
      params: director.at(t), view: new Matrix4().set(...view), proj: new Matrix4().set(...proj),
    }));
    orb.render(list, { seed: index, flip: true, target: orb.out });
    orb.renderer.readRenderTargetPixels(orb.out, 0, 0, orb.w, orb.h, pixels);
    orb.cast(list[list.length >> 1], shade);
    await fetch(`/frame/${index}`, { method: 'POST', body: new Blob([pixels, shade]) });
    if (index % 40 === 0) window.gc?.(); // sent blobs count against a 2 GB quota until collected
    const { light, burstAge, form } = list[list.length >> 1].params;
    return { light, burstAge, form, warm: orb.u.uWarm.value.toArray(), cool: orb.u.uCool.value.toArray(), hot: orb.u.uHot.value.toArray() };
  };
  window.orbReady = true;
}
