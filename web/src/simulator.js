import { Matrix4, PerspectiveCamera, Vector3 } from 'three';
import { Director, parseTimeline } from './director.js';
import { PALETTES } from './orb.js';

const KEYS = { 1: 'gather', 2: 'agitated', 3: 'burst', 4: 'dissolve' };
const LABELS = { gather: 'Gather', agitated: 'Agitate', burst: 'Burst', dissolve: 'Dissolve' };
const KNOBS = [
  ['turb', 'Turbulence', 0, 2], ['spike', 'Tendrils', 0, 3], ['light', 'Heat', 0.2, 2], ['density', 'Density', 0.1, 1],
];
const FLOOR = 1.75, MAX_PIXELS = 2.8e6, FOV = 34;
const $ = (id) => document.getElementById(id);

export function run(orb, canvas, query) {
  // ---- state: live time, or a fixed ?t= for repeatable stills
  const still = query.has('t') ? +query.get('t') : null;
  const director = new Director(parseTimeline(query.get('timeline') ?? '0.4:gather'));
  const tune = { turb: 1, spike: 1, light: 1, density: 1 };
  let time = 0, last = 0, playing = true;
  const fire = (type) => director.add(type, time);

  // ---- camera: drag to orbit, wheel to zoom, slow drift when left alone
  const cam = { yaw: 0.5, pitch: 0.2, dist: 6.4 }, goal = { ...cam };
  let drift = still === null, dragging = false;
  const camera = new PerspectiveCamera(FOV, 1, 0.05, 100);
  canvas.addEventListener('pointerdown', (e) => { dragging = true; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener('pointerup', () => { dragging = false; });
  canvas.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    goal.yaw -= e.movementX * 0.005;
    goal.pitch = Math.max(-0.16, Math.min(1.35, goal.pitch + e.movementY * 0.005));
  });
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    goal.dist = Math.max(2.4, Math.min(16, goal.dist * Math.exp(e.deltaY * 0.001)));
  }, { passive: false });
  canvas.addEventListener('dblclick', () => fire('burst'));

  // ---- HUD
  $('grains').textContent = orb.count.toLocaleString('en');
  for (const [key, type] of Object.entries(KEYS)) {
    const b = document.createElement('button');
    b.innerHTML = `<kbd>${key}</kbd>${LABELS[type]}`;
    b.dataset.type = type;
    b.onclick = () => { fire(type); b.blur(); };
    $('states').append(b);
  }
  const knobs = KNOBS.map(([key, label, min, max]) => {
    const row = document.createElement('label');
    row.innerHTML = `<span>${label}</span><i><u></u></i><input type="range" min="${min}" max="${max}" step="0.01" value="1"><output></output>`;
    const input = row.querySelector('input');
    input.oninput = () => { tune[key] = +input.value; };
    input.onchange = () => input.blur(); // give the keys back
    $('knobs').append(row);
    return { key, max, bar: row.querySelector('u'), out: row.querySelector('output') };
  });
  $('reticle').innerHTML = `<g>${Array.from({ length: 120 }, (_, i) => {
    const r = i % 10 ? 193 : 186;
    return `<line y1="-${r}" y2="-197" transform="rotate(${i * 3})"/>`;
  }).join('')}</g>`;
  const theme = () => {
    const [r, g, b] = PALETTES[orb.palette].warm.map((v) => Math.round(255 * Math.min(1, v * 0.75 + 0.25)));
    document.documentElement.style.setProperty('--accent', `rgb(${r} ${g} ${b})`);
  };
  theme();
  const trace = $('trace').getContext('2d'), history = new Float32Array(180);

  addEventListener('keydown', (e) => {
    if (e.metaKey || e.ctrlKey || e.repeat) return;
    const k = e.key.toLowerCase();
    if (KEYS[k]) fire(KEYS[k]);
    else if (k === ' ') { e.preventDefault(); fire('burst'); }
    else if (k === 'h') document.body.classList.toggle('bare');
    else if (k === 'c') { const names = Object.keys(PALETTES); orb.setPalette(names[(names.indexOf(orb.palette) + 1) % names.length]); theme(); }
    else if (k === 'f') document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
    else if (k === 'r') drift = !drift;
    else if (k === 'p') playing = !playing;
    else if (k === '0') Object.assign(goal, { yaw: 0.5, pitch: 0.2, dist: 6.4 });
  });

  // hide the pointer when it rests, so it is not in the recording
  let rest;
  addEventListener('pointermove', () => {
    document.body.classList.remove('resting');
    clearTimeout(rest);
    rest = setTimeout(() => document.body.classList.add('resting'), 1800);
  });

  // ---- resolution: as sharp as the GPU can hold at 60 fps
  let budget = MAX_PIXELS;
  const fit = () => {
    const w = innerWidth, h = innerHeight;
    const scale = Math.min(devicePixelRatio, Math.sqrt(budget / (w * h)));
    orb.renderer.setPixelRatio(1);
    orb.renderer.setSize(Math.round(w * scale), Math.round(h * scale), false);
    orb.resize(canvas.width, canvas.height);
    camera.aspect = w / h;
    camera.fov = w < h ? 2 * Math.atan(Math.tan(FOV * Math.PI / 360) / (w / h) * 0.8) * 180 / Math.PI : FOV;
    camera.updateProjectionMatrix();
  };
  addEventListener('resize', fit);
  fit();

  const eye = new Vector3();
  let frames = 0, clock = 0, slow = 0;
  const stats = (now) => {
    frames++;
    if (now - clock < 1000) return;
    const fps = (frames * 1000) / (now - clock);
    if (clock) $('fps').textContent = fps.toFixed(0);
    window.orbStats = { fps, width: canvas.width, height: canvas.height, frame: orb.renderer.info.render.frame };
    slow = clock && fps < 54 && !document.hidden ? slow + 1 : 0;
    if (slow > 2 && budget > 1e6) { budget *= 0.82; slow = 0; fit(); }
    frames = 0; clock = now;
  };

  const loop = (now) => {
    const dt = Math.min(0.05, (now - last) / 1000 || 0);
    last = now;
    if (playing) time += dt;
    if (still !== null) time = still;
    if (drift && !dragging) goal.yaw += dt * 0.07;
    const ease = still === null ? 1 - Math.exp(-dt * 7) : 1;
    for (const k in cam) cam[k] += (goal[k] - cam[k]) * ease;
    const p = director.at(time);
    const shake = Math.max(0, p.burstAge) < 1 && p.burstAge > 0 ? 0.03 * Math.exp(-p.burstAge * 5) : 0;
    eye.set(Math.sin(cam.yaw) * Math.cos(cam.pitch), Math.sin(cam.pitch), Math.cos(cam.yaw) * Math.cos(cam.pitch)).multiplyScalar(cam.dist);
    eye.y = Math.max(eye.y, 0.12 - FLOOR);
    camera.position.copy(eye);
    camera.lookAt(shake * Math.sin(time * 91), -0.12 + shake * Math.cos(time * 77), 0);
    camera.updateMatrixWorld();

    p.turb *= tune.turb; p.spike *= tune.spike; p.light *= tune.light;
    orb.u.uDensity.value = tune.density;
    orb.u.uFloor.value = FLOOR;
    orb.u.uExposeAsh.value = 0.15;
    orb.render([{ params: p, view: new Matrix4().copy(camera.matrixWorldInverse), proj: camera.projectionMatrix }],
      { stage: true, seed: orb.renderer.info.render.frame % 1024 });

    stats(now);
    // instruments read the values the shader just used
    const active = p.bursting ? 'burst' : p.state === 'idle' ? 'gather' : p.state;
    for (const b of $('states').children) b.classList.toggle('on', b.dataset.type === active);
    for (const k of knobs) {
      const v = k.key === 'density' ? tune.density : p[k.key];
      k.bar.style.width = `${Math.min(100, (100 * v) / (k.key === 'light' ? 4 : k.max))}%`;
      k.out.textContent = v.toFixed(2);
    }
    $('time').textContent = time.toFixed(2).padStart(6, '0');
    $('energy').textContent = p.light.toFixed(2);
    if (playing) { history.copyWithin(0, 1); history[history.length - 1] = p.light; }
    const { width: w, height: h } = trace.canvas;
    trace.clearRect(0, 0, w, h);
    trace.beginPath();
    history.forEach((v, i) => trace.lineTo((i / (history.length - 1)) * w, h - 4 - (h - 10) * (1 - Math.exp(-v * 0.45))));
    trace.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue('--accent');
    trace.lineWidth = 3;
    trace.stroke();
    const span = innerHeight / Math.tan((camera.fov * Math.PI) / 360) / cam.dist;
    const ring = $('reticle');
    ring.style.width = ring.style.height = `${span * 1.62}px`;
    ring.style.top = `${50 - (0.12 * span * 50) / innerHeight}%`;
    ring.firstChild.setAttribute('transform', `rotate(${(cam.yaw * 180) / Math.PI})`);
    ring.style.opacity = 0.55 * p.form;
    window.orbDrawn = true;
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}
