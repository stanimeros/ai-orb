# AI Orb

A sphere of living, burning dust. It runs in two places with the same renderer:

- **Simulator**: 480,000 particles in the browser, fullscreen, at 60 fps on an Apple M4.
- **Compositor**: a command line tool that puts the orb into handheld phone footage. It recovers the camera's
  path from the video, so the orb floats above your desk and stays in its place while the camera moves.

## Quick start

Needs macOS with ffmpeg and Node 20.19 or newer. `uv` is used for Python if you have it, otherwise `python3`.

```sh
./setup.sh        # Python venv, npm packages, a Chromium for offline rendering, web build
./orb sim         # open the simulator
```

Put the orb into a clip:

```sh
./orb solve clip.mov                          # HDR → SDR, then the camera path
./orb preview clip.mov --desk 540,1300        # a few stills with the orb and the desk grid
./orb render clip.mov --timeline='0.5:gather 5:burst'
```

`--desk` is a pixel on the desk, right under the orb, in the first frame (or in `--frame N`) of
`out/<clip>/footage.mp4`. Change `--size` (share of the frame width) and `--height` (in orb diameters) and run `preview`
again until it looks right: the blue grid must lie flat on the desk. `render` reuses the last settings.

### Simulator keys

| Key | |
|---|---|
| `1` `2` `3` `4` | gather, agitate, burst, dissolve (`space` or a double click also bursts) |
| drag, wheel, `0` | orbit, zoom, reset the camera |
| `R` | slow camera drift on or off |
| `H` | hide the interface |
| `C` | colour: ember, amber, rose, gold, arc (blue), nova (magenta), void (violet), toxic (green) |
| `F` `P` | fullscreen, pause |

The sliders at the bottom right scale the live values. `?t=9&timeline=0:gather,8:burst` in the address draws one fixed moment.

### Output

In `out/<clip>/`, at the clip's own frame rate, short side 1080:

| File | |
|---|---|
| `composite.mp4` | the finished shot, with the original sound |
| `orb_layer.mov` | the orb alone with alpha, ProRes 4444 (`--layer webm` for VP9) |
| `footage_lit.mp4` | with `--lit`: the footage with the orb's light and shadow but no orb. The layer on top of it gives the composite, so you can put titles in between |
| `camera.json` | view and projection matrices per frame, in orb units |

A timeline is a list of `seconds:event`, with the events `gather`, `hatch` (slow, stays half-born), `agitated`, `idle`, `burst` and `dissolve`. Negative times
happen before the clip starts; the default `-6:gather` has the orb there from the first frame. A burst first pulls in and
goes off 0.38 s after its time.

With `--audio sound.wav` the orb moves to a sound: the bass makes it swell and glow, the upper voice pushes its dust outwards.
`--ease 0.8` smooths that out until it only breathes. The sound is not added to the video.

`--shape` picks what the dust becomes: `orb` (the ball), `veil` (ribbons chasing one another around an empty middle) or
`threads` (hair-thin lines with beads of light, fanning out of a few knots that each move on their own).

See `./orb render --help` for the look: `--palette`, `--spill`, `--shadow`, `--dim`, `--ash`, `--bloom`, `--grain`...

## How to film

The solver needs to see the same details from different places. In order of importance:

1. **Move the phone, do not just turn it.** Go sideways 20-40 cm in an arc around the spot. Panning from one place carries no
   depth, and `solve` will refuse the clip.
2. **Have detail on and around the desk.** Keyboard, mat with a print, papers, cables, books. A bare white desk has nothing to
   follow. Something must lie on the desk surface itself near the orb, or its plane cannot be found.
3. **Go slowly and steadily,** in good light. Motion blur is what breaks tracking first.
4. **Lock focus and exposure** (hold a finger on the desk until AE/AF LOCK shows).
5. **One lens, no zoom.** Stay on 1x, and do not get so close that the phone switches to macro.
6. **Action mode off, Cinematic mode off.** Both warp or blur the picture.
7. **Keep the scene still.** Screens may play and a hand may pass, but most of the picture must not move.
8. **Leave room for the orb,** and keep the desk below it in frame.
9. 5-10 seconds is plenty. 30 fps renders in half the time of 60.

Hands and objects do not cover the orb: it is always drawn on top. Keep them behind it or away from it.

## How it works

**Orb.** No particle has a memory. Its position is a function of its random numbers and the time: born on the sphere, then
carried a few steps through a baked, tiling curl-noise field. A small fixed-step integrator turns events into parameters,
so the same timeline gives the same frames live or offline. Inside is a ray-marched body of smoke, fissures and core; the
grains are drawn behind and in front of it, with premultiplied alpha, so dark dust really hides what is behind it.

**Solve.** Corners are followed through every frame with forward-backward checked KLT. COLMAP builds the 3D model on up to 60
keyframes from those tracks, from several starting points, because a flat desk allows wrong solutions that look right.
Every frame is then posed against the 3D points, first on its own, then all together: a hand does not jump from frame to
frame, so moments with few details do not make the orb tremble. How much shake is allowed is measured in the clip itself, and
it looks both ways in time, so the orb does not lag behind the picture.
The desk is the plane that fits the points around your pixel.

**Composite.** The orb is rendered with sub-frame camera positions for motion blur. The footage gets its light, a soft shadow, a
slight stop down and a bend in the air when a burst passes. Black level and grain follow the footage.

## Accuracy

`.venv/bin/python -m tests.synthetic` films a virtual desk with a known, shaky camera (1080x1920, motion blur, noise, HEVC),
solves it and measures where the orb lands:

| Clip | Orb centre, median / worst | Frame-to-frame jitter | Size |
|---|---|---|---|
| Clear texture | 0.1 / 0.3 px | 0.02 px | 0.03% |
| Faint texture, strong noise | 1.7 / 4.4 px, a slow drift | 0.08 px | 0.2% |

It also checks that a pure pan and a featureless clip are refused.

## Limits

- No occlusion by hands or objects in front of the orb.
- One solve per continuous shot. Cut the clip first (`--start`, `--duration`) if it has edits.
- Rolling shutter is not modelled; fast shakes can make the orb swim slightly.
- The desk light treats the scene as one flat surface, so tall objects are lit as if they were desk.
- Developed and tested on Apple silicon only.

## Licence

MIT
