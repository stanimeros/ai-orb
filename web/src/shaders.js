const HEAD = /* glsl */`
precision highp float;
precision highp sampler3D;
uniform sampler3D uFlow;
uniform float uTurb, uSpike, uHeat, uLight, uForm, uSpin, uFlowT, uSqueeze, uBurstAge, uFlash;
uniform vec3 uCool, uWarm, uHot;
uniform float uVeil; // 1 = no ball at all: ribbons of dust travelling around an empty middle
uniform float uTendrils, uReach, uBody; // long arms: how many (0..1), how far out right now; how solid the body is
#define PI 3.14159265
#define KEY vec3(-.449, .798, .4)

vec4 field(vec3 p) { return texture(uFlow, p); }
mat3 rotY(float a) { float c = cos(a), s = sin(a); return mat3(c, 0., -s, 0., 1., 0., s, 0., c); }
const mat3 TILT = mat3(.940, .321, -.117, -.342, .883, -.321, 0., .342, .940);

mat3 spun(float a) { return TILT * rotY(a) * transpose(TILT); }

// temperature → light. Emission is never plain white: it climbs cool → warm → hot.
vec3 ramp(float t) {
  t = max(t, 0.);
  float t2 = t * t;
  return uCool * t * .5 + uWarm * t2 * .7 + uHot * t2 * t2 / (6. + t2 * t2) * 7.;
}
// glowing fissures in the crust, shared by the volume and the grains so they line up
float fissure(vec3 p) {
  vec3 q = p * .2 + vec3(0., uFlowT * .018, uFlowT * .01);
  q += field(q * .9 + .3).xyz * .035;
  vec4 a = field(q), b = field(q * 2.3 + a.xyz * .03);
  float wide = clamp(1. - abs(a.w) * 2.6, 0., 1.), thin = clamp(1. - abs(b.w) * 4.5, 0., 1.);
  float here = smoothstep(-.35, .45, field(p * .13 - uFlowT * .02).w);
  return (pow(wide, 6.) + .55 * pow(thin, 4.) * (.25 + wide)) * (.12 + here);
}
// tendrils pushed out of the surface
float surge(vec3 d) {
  float n = field(d * .23 + vec3(uFlowT * .045, 0., uFlowT * .03)).w;
  return n * .16 + uSpike * pow(clamp(n * 1.5 + .22, 0., 1.), 2.6) * 1.9;
}
`;

// Every grain is a pure function of (its random numbers, the parameters at time t): nothing is stored
// between frames, so any frame can be rendered on its own.
export const grainVertex = /* glsl */`${HEAD}
in vec4 aRand;   // independent uniforms
in vec4 aHome;   // xyz: direction it is born in, w: kind
uniform mat4 uView, uProj;
uniform vec3 uEye;
uniform float uSide, uFocal, uFloor, uDensity, uExposeAsh;
uniform float uCast; // > 0: draw the shadow seen from above instead, this many orb radii from the middle to the edge
uniform vec3 uAmbient;
out vec4 vColor;

vec3 advect(vec3 p, float len, int steps, float hold, float freq) {
  float h = len / float(steps);
  for (int i = 0; i < steps; i++) {
    float r0 = length(p);
    p += field(p * freq + vec3(0., uFlowT * .05, 0.)).xyz * h;
    p *= mix(1., r0 / max(length(p), 1e-3), hold);
  }
  return p;
}
vec3 hashDir(float n) {
  vec3 h = fract(sin(vec3(n, n + 17.3, n + 41.9)) * 43758.5453);
  float z = h.x * 2. - 1., a = h.y * 2. * PI, r = sqrt(1. - z * z);
  return vec3(r * cos(a), z, r * sin(a));
}

void main() {
  float kind = aHome.w;
  vec3 dir = aHome.xyz;
  vec4 R = aRand;
  float age, fade, size, alpha, heat, arm = 0.;
  vec3 p;

  if (uVeil > 1.5) {                     // threads: hair-thin lines fanning out of a few knots, each knot alive on its own
    arm = 1.;
    float T = uFlowT * .42, line = floor(R.w * 430.), k = floor(fract(line * .61803) * 5.);
    vec4 h = fract(sin(vec4(line * 12.9 + 1.7, line * 78.2 + 3.1, line * 37.7 + 5.3, line * 51.3 + 8.9)) * 43758.5453);
    vec4 q = fract(sin(vec4(k * 91.7 + 2.1, k * 47.3 + 6.7, k * 23.9 + 1.3, k * 67.1 + 4.4)) * 43758.5453);
    // where the knot sits: five separate slow walks over a soft shell
    vec3 knot = normalize(hashDir(k * 7.3 + 5.) + .95 * vec3(sin(T * (.5 + .5 * q.x) + q.y * 40.), .8 * sin(T * (.45 + .5 * q.y) + q.z * 40.), sin(T * (.4 + .5 * q.z) + q.x * 40.)));
    float own = .5 + .5 * sin(T * (.7 + .8 * q.w) + q.x * 50.);        // how open its fan is right now
    float warm = pow(.5 + .5 * sin(T * (.9 + .6 * q.z) + q.w * 50.), 4.);    // and now and then it glows up, alone
    vec3 u = normalize(cross(knot, vec3(.31, .9, .27))), v = cross(knot, u);
    bool feeler = h.w < .035;                                          // a few lines leave the shell and come back
    float bead = step(.955, R.y), s = bead > .5 ? 1. - floor(R.z * 3.) * .03 : R.x;
    float az = h.x * 6.283 + T * .25 * (q.y - .5), sway = sin(T * 1.3 + h.y * 6.283);
    float shell = .82 + .12 * sin(T * .8 + q.z * 9.) + .1 * field(knot * .3 + T * .03).w;
    if (feeler) {
      float call = pow(.5 + .5 * sin(T * (.55 + .4 * q.x) + q.z * 60.), 3.), len = call * (.75 + .5 * h.y);
      vec3 side = u * cos(q.w * 6.283) + v * sin(q.w * 6.283);
      p = knot * (shell + len * s) + side * len * (.55 * s * s + .13 * s * sin(s * 6. - T * 2.2)) + (u * (h.x - .5) + v * (h.y - .5)) * .06 * s * (1. - .5 * s);
      fade = smoothstep(.03, .2, call) * (bead > .5 ? 1. : 1. - .5 * s);
    } else {
      float open = (.35 + 1.25 * pow(h.y, .7)) * (.45 + .75 * own) * (.93 + .07 * sway) * s;
      az += .55 * s * s * (h.z - .3) + .1 * sway * s;
      vec3 d = knot * cos(open) + (u * cos(az) + v * sin(az)) * sin(open);
      p = d * shell * (1. + .16 * s * s * (h.z - .4));
      p += field(p * .3 + vec3(0., T * .06, q.x)).xyz * .16 * s;
      fade = .35 + .65 * pow(1. - s, 1.5);
      if (bead > .5) fade = step(.68, h.z);
    }
    p += .16 * vec3(sin(T * .47), .7 * sin(T * .61 + 1.), cos(T * .41)) + (q.xyz - .5) * .22;  // the whole drifts, the parts not quite together
    p += hashDir(R.z * 517. + R.x * 91.) * (bead > .5 ? .004 : .0025);
    age = s; dir = normalize(p + 1e-3);
    size = bead > .5 ? mix(.007, .013, h.x) : .0029;
    alpha = bead > .5 ? .5 : .22;
    heat = bead > .5 ? .8 + .3 * warm : .4 + .5 * exp(-s * 7.) + .25 * warm;
    // see-through: fewer and fainter lines, while knots and beads keep their light
    float thin = 1. - uBody;
    if (bead < .5) {
      float knotty = exp(-s * 9.);
      fade *= mix(1., .3 + .7 * knotty, thin);
      alpha *= mix(1., .25, thin);
    }
    if (!feeler && fract(h.y * 57.3 + h.z * 31.1) < .5 * thin) fade = 0.;
  } else if (uVeil > .5) {               // veil: a few open ribbons, each on its own slow loop, chasing one another
    arm = 1.;
    float id = floor(fract(R.w * 101.7) * 7.), T = uFlowT * .28;
    vec4 h = fract(sin(vec4(id * 12.9 + 1.7, id * 78.2 + 3.1, id * 37.7 + 5.3, id * 51.3 + 8.9)) * 43758.5453);
    float along = pow(R.x, .85);                                     // 0 = head, 1 = tail
    float span = 2.2 + 2.4 * h.x, a = h.y * 6.283 + T * (.75 + .5 * h.z) * (h.w < .3 ? -1. : 1.) - along * span * (h.w < .3 ? -1. : 1.);
    vec3 w = normalize(hashDir(id * 3.7 + 21.) + .55 * vec3(sin(T * .37 + id), .4 * cos(T * .29 + id * 2.), sin(T * .31 + id * 4.)));
    vec3 u = normalize(cross(w, vec3(.31, .9, .27))), v = cross(w, u);
    float rad = (.82 + .5 * h.x) * (1. + .22 * sin(2. * a + T * .8 + h.z * 9.) + .12 * sin(3. * a - T * .6));
    vec3 mid = .2 * vec3(sin(T * .43 + h.x * 30.), .6 * sin(T * .53 + h.y * 30.), cos(T * .39 + h.z * 30.));
    p = mid + (u * cos(a) + v * sin(a)) * rad + w * .3 * sin(2. * a - T * .5 + h.y * 12.);
    // across the ribbon: mostly fine threads, folding over as it goes
    float thread = R.y < .7 ? (floor(R.y * 40.) + .5) / 28. : fract(R.y * 13.7);
    float fold = a * 1.3 + T * .6 + h.z * 6.3, taper = smoothstep(0., .22, along) * smoothstep(1., .45, along);
    float wide = (.035 + .23 * taper * (.6 + .4 * sin(a * 2. + T))) * (.8 + .5 * uReach);
    p += (w * cos(fold) + (u * cos(a) + v * sin(a)) * sin(fold)) * (thread - .5) * wide * 2.;
    p += field(p * .24 + vec3(0., T * .05, h.w)).xyz * (.16 + .3 * along * along);
    p += hashDir(R.z * 517. + R.y * 91.) * (.006 + .5 * pow(R.z, 9.) + .12 * along * along * R.z * R.z); // the tail frays into loose dust
    age = along; dir = normalize(p + 1e-3);
    float bead = pow(.5 + .5 * sin(along * span * 2.4 + T * 3.1 + h.x * 20.), 5.); // light running along the threads
    fade = smoothstep(0., .03, along) * pow(1. - along, .7);
    size = mix(.0024, .0062, pow(R.z, 6.));
    alpha = .55; heat = (.42 + .75 * bead + .35 * smoothstep(.16, 0., along)) * (.75 + .5 * step(.8, fract(R.z * 17.3)));
  } else if (kind < .5) {                // crust: grains drifting over the surface
    float life = R.x + uFlowT * (.10 + .10 * R.y);
    age = fract(life);
    dir = normalize(dir + .9 * hashDir(floor(life) + R.z * 91.));
    p = dir * mix(.86, 1.05, R.w * R.w);
    p = advect(p, age * (.25 + .5 * uTurb), 5, .75, .25);
    fade = smoothstep(0., .12, age) * smoothstep(1., .75, age);
    size = mix(.0028, .0085, pow(R.z, 7.));
    alpha = .9; heat = .8;
  } else if (kind < 1.5 && fract(R.w * 29.31) < uTendrils * .5) { // tendrils: living ropes of dust that feel their way out
    arm = 1.;
    float id = floor(fract(R.w * 101.7) * 26.);
    vec3 h = fract(sin(vec3(id * 12.9 + 1.7, id * 78.2 + 3.1, id * 37.7 + 5.3)) * 43758.5453);
    float s = pow(R.x, .8), wave = uFlowT * (.55 + .5 * h.y) + h.z * 40.;
    vec3 root = normalize(hashDir(id * 3.7 + 11.) + .35 * vec3(sin(wave * .31), sin(wave * .23 + 2.), cos(wave * .27)));
    vec3 side = normalize(cross(root, hashDir(id * 5.1 + 2.))), up = cross(root, side);
    float len = uReach * (.55 + 1.5 * h.x * h.x) * (.65 + .35 * sin(wave * .7));
    float curl = (h.y - .5) * 5.5 + 1.1 * sin(wave * .5);              // each one bends its own way
    float bow = curl * s * s * .5;
    p = root * (.8 + len * s * cos(bow * .8)) + side * len * s * sin(bow) + up * len * .16 * s * sin(s * 7. - wave * 2.4);
    p += field(p * .22 + vec3(0., uFlowT * .03, h.z)).xyz * .35 * s * len;
    // a few fibres twisted into a rope that thins towards the tip
    float fibre = floor(R.y * 7.), turn = fibre * .9 + s * 9. - uFlowT * .8;
    float girth = (.15 * pow(1. - s, 1.5) + .012) * (.45 + .55 * len);
    p += (side * cos(turn) + up * sin(turn)) * girth * (.35 + .65 * fract(fibre * .618)) + hashDir(R.z * 517. + R.y * 91.) * girth * .35 * R.z;
    age = s; dir = root;
    fade = smoothstep(0., .04, s) * smoothstep(1., .8, s) * smoothstep(.02, .25, uReach);
    size = mix(.003, .0075, R.z * R.z * R.z);
    alpha = 1.; heat = mix(.3, 1.35, step(.84, fract(R.z * 17.3))) * (1. - .3 * s) + .35 * smoothstep(.88, 1., s); // dark flesh, a few glowing veins
  } else if (kind < 1.5) {               // strands: grains sharing a birthplace string out into filaments
    age = fract(R.x + uFlowT * .055);
    p = dir * mix(.93, 1.12, fract(R.w * 7.13));
    p = advect(p, age * (2.2 + 1.3 * uTurb), 12, .9, .19);
    p += (hashDir(R.y * 571.) * (.003 + .045 * age * age)) * R.z * R.z;
    fade = smoothstep(0., .06, age) * pow(1. - age, .6);
    size = mix(.0024, .005, R.y * R.y);
    alpha = .8; heat = .35 + 1.15 * step(.8, fract(R.w * 13.7)) * (1. - .7 * age);
  } else if (kind < 2.5) {               // halo: thin tilted orbits of loose dust
    float rad = 1.22 + 1.25 * pow(R.y, 2.2);
    float a = R.x * 2. * PI + uFlowT * .55 / pow(rad, 1.5);
    float lift = (R.z - .5) * .16 * rad;
    p = TILT * vec3(cos(a) * rad, lift, sin(a) * rad);
    p = advect(p, .22 + .5 * uTurb, 4, .35, .22);
    age = .5;
    fade = .4 + .6 * smoothstep(-.1, .35, field(p * .3).w);
    size = mix(.0025, .009, pow(R.w, 8.));
    alpha = .6; heat = .3;
  } else if (kind < 3.5) {               // embers: thrown off the surface, bright and short-lived
    float life = R.x + uFlowT * (.25 + .3 * R.y);
    age = fract(life);
    dir = hashDir(floor(life) + R.z * 77.);
    p = dir * (.95 + age * (.35 + 1.1 * R.w * R.w) * (.6 + uTurb));
    p = advect(p, age * 1.1, 5, 0., .3);
    fade = smoothstep(0., .05, age) * pow(1. - age, 1.6);
    size = mix(.0016, .0045, R.y * R.y * R.y);
    alpha = 0.; heat = 1.5;
  } else {                               // shockwave: only alive after a burst
    age = max(uBurstAge, 0.);
    float reach = 1. - exp(-age * 2.1);
    float a = R.x * 2. * PI, disc = step(.35, R.y);
    vec3 ring = TILT * vec3(cos(a), (R.z - .5) * .05, sin(a));
    p = mix(hashDir(R.x * 913. + R.z * 77.), ring, disc) * (.9 + (3.6 + .5 * disc) * reach * (1. - .22 * R.w * R.w));
    p += field(p * .3).xyz * .22 * reach;
    fade = step(0., uBurstAge) * exp(-age * 2.4) * (1. - R.w * .7);
    size = mix(.002, .006, R.w * R.w);
    alpha = .5; heat = .9 + .5 * R.y;
  }

  if (kind < 2.5) {
    vec3 d = normalize(p);
    if (arm < .5) p += d * surge(d) * (kind < 1.5 ? 1. : .5) * mix(.35, 1., R.w);
    // burst: thrown outwards, hanging, then pulled home
    float b = max(uBurstAge, 0.);
    float kick = (1. - exp(-b * 7.)) * exp(-b * 1.15) * step(0., uBurstAge);
    p += (d + field(p * .27).xyz * .7) * kick * (.12 + 2.3 * pow(R.w, 2.5));
  }
  p *= 1. - (uVeil > .5 ? .1 : .3) * uSqueeze;
  if (uVeil < .5) p = spun(uSpin * (kind < 1.5 ? 1. - .45 * abs(dir.y) : .6)) * p;

  // forming: dust is pulled off the surface below in ropes that spiral in and climb into the sphere
  float rope = (floor((kind > .5 && kind < 1.5 ? R.w : R.z) * 80.) + .5) / 80.;
  vec4 H = fract(sin(rope * vec4(911.3, 473.7, 1571.1, 269.9)) * vec4(43758.5, 22578.1, 19642.3, 31415.9));
  float f = clamp(uForm * 1.75 - .3 * H.x - .45 * R.x, 0., 1.);
  if (kind > 2.5 && uVeil < .5) fade *= smoothstep(.6, 1., uForm);
  else if (f < 1.) {
    float a = H.y * 2. * PI, spread = .4 + 4.4 * sqrt(H.z);
    vec3 loose = hashDir(R.y * 313. + R.x * 71.) * (.05 + pow(R.y, 5.)) * (.2 + H.w * H.w);
    vec3 q = vec3(cos(a) * spread, -uFloor + .02 + .12 * R.y * R.y, sin(a) * spread) + loose * vec3(1.6, .1, 1.6);
    float e = f * f * (3. - 2. * f);
    vec3 m = vec3(mix(q.x, p.x, pow(e, .7)), mix(q.y, p.y, pow(e, 2.)), mix(q.z, p.z, pow(e, .7)));
    m = rotY((1. - e) * 4.2) * m;
    float air = e * (1. - e);
    m += field(m * .16 + uFlowT * .03).xyz * 1.5 * air;
    p = m + field(m * .42).xyz * .4 * air + loose * air * .8;
    fade *= smoothstep(0., .22, f);
    heat *= .3 + .7 * e + 2.2 * air * step(.8, fract(R.y * 17.)) ;
  }

  if (uCast > 0.) {                      // what this grain takes from the light above it
    gl_Position = vec4(p.x / uCast, p.z / uCast, 0., 1.);
    gl_PointSize = 2.5;
    // a line's shadow does not get weaker because the line glows less
    float solid = arm > .5 && uVeil > 1.5 ? (size > .005 ? 2.5 : 1.) * smoothstep(0., .1, fade) : fade * alpha;
    vColor = vec4(solid);
    if (fade < .004) gl_Position = vec4(2., 2., 2., 1.);
    return;
  }

  vec4 v = uView * vec4(p, 1.);
  gl_Position = uProj * v;
  // two passes, behind and in front of the volume
  float front = dot(p, uEye) / length(uEye) > 0. ? 1. : 0.;
  if (front != uSide || fade < .004 || R.y > uDensity || v.z > -.05) { gl_Position = vec4(2., 2., 2., 1.); gl_PointSize = 0.; return; }

  float px = size * 2. * uFocal / -v.z;
  float cover = min(1., px * px / 1.44);
  gl_PointSize = max(px, 1.2) + .6;

  float r = length(p);
  vec3 n = p / max(r, 1e-3);
  float crack = uVeil > .5 ? .5 : arm > .5 ? .42 : kind < 2.5 ? fissure(spun(-uSpin) * p) : 1.;
  float falloff = 1. / (1. + 2.2 * max(r - .85, 0.) * max(r - .85, 0.));
  float open = kind > .5 && kind < 1.5 ? .45 : .1;
  if (arm > .5) falloff = 1.;
  if (f < 1.) falloff = mix(.7, falloff, f);
  float T = heat * falloff * (open + 1.5 * crack) * (.55 + .4 * uLight);
  vec3 glow = ramp(T) * (kind > 2.5 && kind < 3.5 ? 1.6 : 1.);
  // grains facing away from the core only catch the light of the room
  float key = .16 + .84 * pow(clamp(dot(n, KEY) * .75 + .25, 0., 1.), 1.5);
  float rim = pow(1. - abs(dot(n, normalize(uEye - p))), 3.);
  float pit = .3 + .7 * smoothstep(-.3, .35, field(p * .55).w);
  key = key * (1. - .45 * smoothstep(.95, .8, r)) + rim * .35;
  vec3 ash = uAmbient * uExposeAsh * key * pit * (.5 + R.y);
  float a = alpha * fade * cover;
  vColor = vec4(ash * a + glow * fade * cover, a);
}`;

export const grainFragment = /* glsl */`
precision highp float;
in vec4 vColor;
out vec4 o;
void main() {
  float d = length(gl_PointCoord - .5) * 2.;
  o = vColor * smoothstep(1., .35, d);
}`;

export const quadVertex = /* glsl */`
in vec3 position;
out vec2 vUv;
void main() { vUv = position.xy * .5 + .5; gl_Position = vec4(position.xy, 0., 1.); }`;

// The body: smoke that absorbs, fissures and a core that emit.
export const volumeFragment = /* glsl */`${HEAD}
in vec2 vUv;
out vec4 o;
uniform mat4 uInvProj, uInvView;
uniform vec3 uEye, uAmbient;
uniform float uJitter, uExposeAsh;
const int STEPS = 44;

void main() {
  vec4 far = uInvProj * vec4(vUv * 2. - 1., 1., 1.);
  vec3 rd = normalize(mat3(uInvView) * (far.xyz / far.w));
  float bound = 1.2 + uSpike * .3;
  float b = dot(uEye, rd), c = dot(uEye, uEye) - bound * bound, h = b * b - c;
  o = vec4(0.);
  if (h <= 0. || uForm < .02 || uVeil > .5) return;
  h = sqrt(h);
  float t0 = max(-b - h, 0.), t1 = -b + h, dt = (t1 - t0) / float(STEPS);
  float dither = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(.06711056, .00583715))) + uJitter);
  float grown = smoothstep(.35, 1., uForm), open = max(uBurstAge, 0.);
  float blown = step(0., uBurstAge) * exp(-open * 1.1) * (1. - exp(-open * 9.));
  float scale = (1. - .3 * uSqueeze) * mix(.55, 1., grown);
  vec3 light = vec3(0.);
  float T = 1.;
  mat3 unspin = spun(-uSpin);
  for (int i = 0; i < STEPS; i++) {
    vec3 p = (uEye + rd * (t0 + (float(i) + dither) * dt)) / scale;
    float r = length(p);
    vec3 d = p / max(r, 1e-3), q = unspin * p;
    float edge = r - surge(d) * .14;
    float n = field(q * .24 + field(q * .17 + uFlowT * .012).xyz * .05 + vec3(0., uFlowT * .02, 0.)).w;
    float fine = field(q * .71 - vec3(0., uFlowT * .03, 0.)).w;
    float body = smoothstep(1.0, .8, edge + n * .22 + fine * .08) * smoothstep(-.42, .25, n + fine * .4 + .16);
    float crust = body * smoothstep(.35, .8, r);
    float dens = crust * 11. * uBody * grown * (1. - .85 * blown);
    float cr = fissure(q) * body * smoothstep(1.08, .8, edge);
    float core = exp(-r * r * 16.) * 2. + exp(-r * r * 3.4) * .4 * (.6 + n);
    float e = (cr * 1.7 * (.45 + .8 * exp(-r * 1.2)) + core) * grown;
    vec3 glow = ramp(e * (.55 + .4 * uLight)) * 6.;
    float key = pow(clamp(dot(d, KEY) * .75 + .25, 0., 1.), 1.5) * (.4 + .6 * smoothstep(-.3, .4, fine));
    vec3 ash = uAmbient * uExposeAsh * key * .22 + ramp(.5 * exp(-r * 1.7) * (.4 + .5 * uLight)) * .2;
    float a = 1. - exp(-dens * dt);
    light += T * (glow * dt + ash * a);
    T *= 1. - a;
    if (T < .01) break;
  }
  o = vec4(light, 1. - T);
}`;

// Grains piled up seen from above → how much light is missing on the surface, 0..1
export const castFragment = /* glsl */`
precision highp float;
in vec2 vUv; out vec4 o;
uniform sampler2D uTex; uniform vec2 uTexel; uniform float uGain;
void main() {
  // a tight blur keeps the lines readable, a wide one is the penumbra of a room lamp
  float near = 0., far = 0., wn = 0., wf = 0.;
  for (int y = -12; y <= 12; y++) for (int x = -12; x <= 12; x++) {
    vec2 k = vec2(x, y);
    float a = exp(-dot(k, k) / 5.), b = exp(-dot(k, k) / 70.), s = texture(uTex, vUv + k * uTexel).r;
    near += s * a; wn += a; far += s * b; wf += b;
  }
  o = vec4(vec3(1. - exp(-uGain * (.5 * near / wn + .5 * far / wf))), 1.);
}`;

export const copyFragment = /* glsl */`
precision highp float;
in vec2 vUv; out vec4 o;
uniform sampler2D uTex; uniform float uGain;
void main() { o = texture(uTex, vUv) * uGain; }`;

export const downFragment = /* glsl */`
precision highp float;
in vec2 vUv; out vec4 o;
uniform sampler2D uTex; uniform vec2 uTexel;
void main() {
  vec3 s = texture(uTex, vUv).rgb * 4.;
  s += texture(uTex, vUv + uTexel * vec2(1., 1.)).rgb + texture(uTex, vUv + uTexel * vec2(-1., 1.)).rgb;
  s += texture(uTex, vUv + uTexel * vec2(1., -1.)).rgb + texture(uTex, vUv + uTexel * vec2(-1., -1.)).rgb;
  o = vec4(min(s / 8., vec3(60.)), 1.);
}`;

export const upFragment = /* glsl */`
precision highp float;
in vec2 vUv; out vec4 o;
uniform sampler2D uTex; uniform vec2 uTexel; uniform float uGain;
void main() {
  vec3 s = vec3(0.);
  s += texture(uTex, vUv + uTexel * vec2(2., 0.)).rgb + texture(uTex, vUv - uTexel * vec2(2., 0.)).rgb;
  s += texture(uTex, vUv + uTexel * vec2(0., 2.)).rgb + texture(uTex, vUv - uTexel * vec2(0., 2.)).rgb;
  s += 2. * (texture(uTex, vUv + uTexel).rgb + texture(uTex, vUv - uTexel).rgb);
  s += 2. * (texture(uTex, vUv + uTexel * vec2(1., -1.)).rgb + texture(uTex, vUv + uTexel * vec2(-1., 1.)).rgb);
  o = vec4(s / 12. * uGain, 1.);
}`;

// Tone map. uStage = 1 adds the simulator's dark room, 0 leaves premultiplied RGBA for compositing.
export const finalFragment = /* glsl */`
precision highp float;
in vec2 vUv; out vec4 o;
uniform sampler2D uTex, uBloom, uGlow;
uniform mat4 uInvProj, uInvView, uViewProj;
uniform vec3 uEye, uWarm, uCool;
uniform float uStage, uBloomGain, uFloor, uLight, uSeed, uFlip, uShock;

vec3 tone(vec3 c) {
  c = pow(1. - exp(-c * 1.25), vec3(1. / 2.2));
  return mix(c, c * c * (3. - 2. * c), .75);
}
float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233)) + uSeed) * 43758.5453); }
float grid(vec2 p, float w) {
  vec2 g = abs(fract(p - .5) - .5) / (fwidth(p) * w);
  return 1. - min(min(g.x, g.y), 1.);
}
void main() {
  vec2 uv = uFlip > .5 ? vec2(vUv.x, 1. - vUv.y) : vUv;
  vec4 c = texture(uTex, uv);
  vec3 bloom = texture(uBloom, uv).rgb * uBloomGain;
  if (uStage > .5) {
    vec4 far = uInvProj * vec4(uv * 2. - 1., 1., 1.);
    vec3 rd = normalize(mat3(uInvView) * (far.xyz / far.w));
    vec3 bg = vec3(.0016, .002, .003) * (1. - .5 * length(uv - .5));
    if (rd.y < -.001) {
      float t = (uEye.y + uFloor) / -rd.y;
      vec3 p = uEye + rd * t;
      float d2 = dot(p, p), fog = exp(-length(p.xz) * .13);
      vec3 pool = (uWarm * .55 + uCool * .45) * uLight * pow(uFloor / sqrt(d2), 3.) * .13;
      float lines = grid(p.xz, 1.1) * .55 + grid(p.xz / 5., 1.3);
      float ring = exp(-abs(length(p.xz) - uShock) * 5.) * exp(-uShock * .45) * step(.01, uShock);
      bg += fog * (vec3(.0015, .002, .003) + pool * .55 + lines * (vec3(.006, .008, .012) + pool * 1.5) + ring * uWarm * .25);
      // glossy floor: reflect the ray and look the orb up on a card facing the camera
      vec3 rr = vec3(rd.x, -rd.y, rd.z), n = normalize(uEye);
      float k = -dot(p, n) / dot(rr, n);
      vec4 s = uViewProj * vec4(p + rr * k, 1.);
      vec2 ruv = s.xy / s.w * .5 + .5;
      if (k > 0. && all(greaterThan(ruv, vec2(0.))) && all(lessThan(ruv, vec2(1.))))
        bg += texture(uGlow, ruv).rgb * .16 * fog * pow(1. + rd.y, 2.);
    }
    vec3 col = tone(bg * (1. - c.a) + c.rgb + bloom);
    o = vec4(col + (hash(gl_FragCoord.xy) - .5) / 90., 1.);
  } else {
    vec3 col = tone(c.rgb + bloom);
    float dither = (hash(gl_FragCoord.xy) + hash(gl_FragCoord.yx + 7.) - 1.) / 255.;
    o = vec4(max(col + dither * step(.002, col), 0.), c.a);
  }
}`;
