# AI Orb

A living orb of dust that floats above your real desk. Film with your phone, and it stays in place while the camera moves.

![The orb floating above a desk, in handheld phone footage](docs/orb.jpg)

## Run it

macOS, ffmpeg, Node 20.19+.

```sh
./setup.sh
./orb sim                                  # the orb in the browser
./orb solve clip.mov                       # find the camera's path
./orb preview clip.mov --desk 540,1300     # the pixel of the desk it floats over
./orb render clip.mov --shape threads --body .1 --shadow .54 --spill 4
```

Move the phone sideways while you film, with a few objects around the spot. Everything else: `./orb render --help`.

## How it works

- **Dust:** 480,000 particles in WebGL shaders (three.js). It can move to a sound.
- **Camera:** OpenCV follows details in the video, COLMAP turns them into a 3D path. On a test clip the orb stays within 0.3 px.
- **Blend:** Python adds the orb's light, the shadow its own threads cast on the desk, motion blur and grain to the footage.

MIT
