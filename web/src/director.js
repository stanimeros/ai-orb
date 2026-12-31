// Turns a list of timed events into the orb's parameters at time t.
// Fixed-step integration from t = 0: the same events always give the same orb, live or offline.

const MOODS = {
  newborn:  { turb: 0.4, spike: 0.06, heat: 0.75, swirl: 0.22, flow: 0.32, reach: 0.62 },
  idle:     { turb: 0.55, spike: 0.18, heat: 0.85, swirl: 0.35, flow: 0.45, reach: 1 },
  agitated: { turb: 1.15, spike: 0.8, heat: 1.6,  swirl: 1.15, flow: 1.5, reach: 1.27 },
};
const STEP = 1 / 240;
const GATHER = 3.4, DISSOLVE = 2.6; // seconds
const HATCH = 12, UNRIPE = 0.86;    // `hatch` grows slowly and never quite closes: dust keeps climbing into it
export const WINDUP = 0.38;         // a burst implodes first, then blows
export const EVENTS = ['gather', 'hatch', 'idle', 'agitated', 'burst', 'dissolve'];

const smooth = (x) => { x = Math.min(1, Math.max(0, x * 2.2 - 1.2)); return x * x * (3 - 2 * x); };
const start = () => ({
  ...MOODS.idle, form: 0, formTo: 0, formTime: GATHER, mood: 'idle', state: 'dormant',
  spin: 0, flowT: 0, burstAt: -1e3,
});

export class Director {
  /** events: [{ t: seconds, type: one of EVENTS }] */
  constructor(events = [], sound = null) {
    this.sound = sound; // { rate, low: [0..1], high: [0..1] }: the orb moves to this sound
    this.events = [...events].sort((a, b) => a.t - b.t);
    this.reset();
  }

  reset() {
    this.n = 0;
    this.next = 0;
    this.cur = start();
    this.prev = { ...this.cur };
  }

  add(type, t) {
    this.events.push({ t, type });
  }

  #hear(t) {
    if (!this.sound) return { low: 0, high: 0 };
    const { rate, low, high } = this.sound, x = Math.min(Math.max(0, t * rate), low.length - 1), i = Math.floor(x), f = x - i;
    const at = (a) => a[i] + ((a[i + 1] ?? a[i]) - a[i]) * f;
    return { low: at(low), high: at(high) };
  }

  #apply({ t, type }) {
    const s = this.cur;
    if (type === 'burst') { s.burstAt = t + WINDUP; return; }
    s.state = type;
    if (type === 'dissolve') { s.formTo = 0; s.formTime = DISSOLVE; return; }
    s.formTo = type === 'hatch' ? UNRIPE : 1;
    s.formTime = type === 'hatch' ? HATCH : GATHER;
    s.mood = { agitated: 'agitated', hatch: 'newborn' }[type] ?? 'idle';
  }

  #step() {
    this.prev = { ...this.cur };
    const t = this.n * STEP;
    while (this.next < this.events.length && this.events[this.next].t <= t) this.#apply(this.events[this.next++]);
    const s = this.cur, mood = MOODS[s.mood];
    const k = 1 - Math.exp(-STEP * 2.6);
    for (const key in mood) s[key] += (mood[key] - s[key]) * k;
    const d = STEP / s.formTime;
    s.form += Math.max(-d, Math.min(d, s.formTo - s.form));
    const rush = 1 + 3 * Math.exp(-Math.max(0, t - s.burstAt) * 2.2) * (t > s.burstAt ? 1 : 0);
    const { low, high } = this.#hear(t);
    s.spin += (s.swirl + 1.1 * low) * rush * STEP;
    s.flowT += (s.flow + 1.6 * low + 1.2 * high) * rush * STEP;
    this.n++;
  }

  at(t) {
    t = Math.max(0, t);
    if (t < (this.n - 1) * STEP) this.reset();
    while (this.n * STEP <= t) this.#step();
    const f = t / STEP - (this.n - 1), a = this.prev, b = this.cur, out = { ...b };
    for (const key of ['turb', 'spike', 'heat', 'reach', 'form', 'spin', 'flowT']) out[key] = a[key] + (b[key] - a[key]) * f;

    const { low, high } = this.#hear(t);
    out.reach *= smooth(out.form);
    if (this.sound) {
      out.reach *= 0.15 + 0.4 * low + 0.95 * high;
      out.turb += 0.55 * high;
      out.spike += 0.3 * low + 0.75 * high;
      out.heat *= 0.4 + 0.35 * low + 0.3 * high;
    }

    const age = t - out.burstAt;
    const wind = Math.min(1, Math.max(0, age / WINDUP + 1)) ** 2;
    out.squeeze = age < 0 ? wind : Math.exp(-age * 9);
    out.squeeze -= 0.55 * low; // swells with the bass
    out.burstAge = age;
    out.flash = age < 0 ? wind * 0.8 : 3.2 * Math.exp(-age * 5) + 0.7 * Math.exp(-age * 1.3);
    const beat = 1 + 0.1 * Math.sin(t * 2.1) + 0.05 * Math.sin(t * 5.3 + 1);
    out.light = (out.heat * beat + out.flash) * out.form ** 3;
    out.bursting = age > -WINDUP && age < 1.6;
    return out;
  }
}

/** "0:gather 5:agitated 8:burst" → events */
export const parseTimeline = (text) => text.trim().split(/[\s,]+/).map((item) => {
  const [t, type] = item.split(':');
  return { t: +t, type };
});
