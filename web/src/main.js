import { WebGLRenderer } from 'three';
import { Orb } from './orb.js';

const query = new URLSearchParams(location.search);
const canvas = document.getElementById('view');
const renderer = new WebGLRenderer({ canvas, antialias: false, alpha: false, powerPreference: 'high-performance' });
const orb = new Orb(renderer, {
  count: +(query.get('count') ?? 480000), seed: +(query.get('seed') ?? 7), palette: query.get('palette') ?? 'ember',
});
const { run } = query.has('offline') ? await import('./offline.js') : await import('./simulator.js');
run(orb, canvas, query);
