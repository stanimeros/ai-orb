"""orb: put the orb into phone footage. solve → preview → render."""
import argparse
import json
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

from .anchor import orb_camera, place, slip
from .render import Compositor, OrbRenderer, ambient_near, preview, render
from .solve import solve
from .video import ClipError, make_plate, probe, read_frames


def work_dir(args):
    d = Path(args.out) if args.out else Path("out") / Path(args.clip).stem
    d.mkdir(parents=True, exist_ok=True)
    return d


def cmd_solve(args):
    d = work_dir(args)
    (d / "solve.npz").unlink(missing_ok=True)
    print("Preparing footage")
    info = make_plate(args.clip, d / "footage.mp4", args.start, args.duration)
    print(f"  {info['width']}x{info['height']}, {float(info['fps']):g} fps, {info['duration']:.1f} s")
    s = solve(d / "footage.mp4")
    counts = np.array([len(X) for X, _ in s["tracks"]])
    np.savez_compressed(d / "solve.npz", size=s["size"], K=s["K"], R=s["R"], t=s["t"], solved=s["solved"], points=s["points"],
                        counts=counts, X=np.concatenate([X for X, _ in s["tracks"]]), x=np.concatenate([x for _, x in s["tracks"]]),
                        stats=json.dumps(s["stats"]), fps=str(info["fps"]))
    st = s["stats"]
    print(f"Solved {st['solved_share']:.0%} of {st['frames']} frames, reprojection error {st['reprojection_rmse_px']} px "
          f"(worst frame {st['worst_frame_rmse_px']}), {st['points']} 3D points, parallax {st['parallax_px']} px, "
          f"{st['horizontal_fov_deg']} deg wide")
    for w in s["warnings"]:
        print("warning:", w)
    print(f"Next: ./orb preview {args.clip} --desk X,Y")


def load(d):
    if not (d / "solve.npz").exists():
        raise ClipError(f"No solve in {d}. Run ./orb solve first (with the same --out).")
    z = np.load(d / "solve.npz")
    s = {k: z[k] for k in ("K", "R", "t", "solved", "points")}
    cut = np.cumsum(z["counts"])[:-1]
    s["tracks"] = list(zip(np.split(z["X"], cut), np.split(z["x"], cut)))
    s["size"] = tuple(int(v) for v in z["size"])
    return s, json.loads(str(z["stats"])), Fraction(str(z["fps"]))


def prepare(args):
    """Settings are remembered in the work folder, so render repeats what the last preview showed."""
    d = work_dir(args)
    s, stats, fps = load(d)
    saved = d / "settings.json"
    cfg = json.loads(saved.read_text()) if saved.exists() else {}
    defaults = dict(desk=None, frame=0, height=1.1, size=0.34, palette="ember", spill=1.0, dim=0.1, ash=0.15, bloom=1.0, soften=0.5, grain=1.0, seed=7, tendrils=0.0, body=1.0, shadow=0.34, shape="orb", ease=0.0)
    for k, v in defaults.items():
        given = getattr(args, k)
        cfg[k] = given if given is not None else cfg.get(k, v)
    if cfg["desk"] is None:
        w, h = s["size"]
        raise ClipError(f"Say where the orb floats: --desk X,Y, a pixel on the desk in frame {cfg['frame']} of {d / 'footage.mp4'} ({w}x{h}).")
    if not 0 <= cfg["frame"] < len(s["R"]):
        raise ClipError(f"--frame must be between 0 and {len(s['R']) - 1}.")
    anchor, support = place(s, cfg["desk"], cfg["frame"], cfg["height"], cfg["size"])
    saved.write_text(json.dumps(cfg, indent=1))
    miss = np.linalg.norm(slip(s, anchor), axis=1)
    print(f"Desk plane from {support} points; picture and solve differ by {np.nanmedian(miss):.2f} px around the orb (95%: {np.nanpercentile(miss, 95):.2f})")
    if support < 60:
        print("warning: few points on this surface, check that the grid in the preview lies flat on the desk")
    frames = [f for i, f in zip(range(cfg["frame"] + 1), read_frames(d / "footage.mp4"))]
    ref = frames[-1]
    orb = lambda timeline, audio=None: OrbRenderer(s["size"], timeline, anchor["floor"], cfg["palette"], ambient_near(ref, cfg["desk"]),
                                       cfg["ash"], cfg["bloom"], seed=cfg["seed"], audio=audio, tendrils=cfg["tendrils"], body=cfg["body"], shape=cfg["shape"], ease=cfg["ease"])
    comp = Compositor(s, anchor, [ref], cfg["spill"], cfg["dim"], cfg["soften"], cfg["grain"], cfg["shadow"])
    return d, s, stats, fps, cfg, anchor, orb, comp


def cmd_preview(args):
    d, s, _, _, cfg, anchor, orb, comp = prepare(args)
    preview(d / "footage.mp4", s, anchor, cfg["frame"], d / "preview.jpg", orb("-6:gather"), comp, cfg["desk"])
    print(d / "preview.jpg")


def cmd_render(args):
    d, s, stats, fps, cfg, anchor, orb, comp = prepare(args)
    began = time.time()
    done = render(d / "footage.mp4", s, anchor, fps, d, orb(args.timeline, args.audio), comp, args.layer, args.lit, args.samples, args.shutter)
    track = {
        "note": "Units: orb radii. Origin: orb centre, +Y up. OpenGL matrices, row-major: clip = projection * view * point.",
        "size": s["size"], "fps": float(fps), "floor": anchor["floor"], "settings": cfg, "timeline": args.timeline, "solve": stats,
        "frames": [{"solved": bool(s["solved"][i]), "view": v.ravel().round(6).tolist(), "projection": p.ravel().round(6).tolist()}
                   for i in range(len(s["R"])) for v, p in [orb_camera(anchor, s["R"][i], s["t"][i], s["K"], s["size"])]],
    }
    (d / "camera.json").write_text(json.dumps(track))
    seconds = len(s["R"]) / float(fps)
    print(*done, d / "camera.json", sep="\n")
    print(f"{time.time() - began:.0f} s for {seconds:.1f} s of footage")


def main():
    p = argparse.ArgumentParser(prog="orb", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    pair = lambda s: [float(v) for v in s.split(",")]

    def command(name, fn, text):
        c = sub.add_parser(name, help=text, description=text, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        c.add_argument("clip", help="the phone clip")
        c.add_argument("--out", help="work folder (default: out/<clip name>)")
        c.set_defaults(fn=fn)
        return c

    c = command("solve", cmd_solve, "Convert the clip to SDR and recover the camera path.")
    c.add_argument("--start", type=float, default=0.0, help="skip this many seconds")
    c.add_argument("--duration", type=float, help="use only this many seconds")

    for name, fn, text in (("preview", cmd_preview, "Four stills with the orb in place, for tuning."),
                           ("render", cmd_render, "Render the composite, the orb layer and the camera track.")):
        c = command(name, fn, text)
        c.add_argument("--desk", type=pair, metavar="X,Y", help="pixel on the desk under the orb, in --frame")
        c.add_argument("--frame", type=int, help="frame --desk and --size refer to (0)")
        c.add_argument("--height", type=float, help="orb centre above the desk, in orb diameters (1.1)")
        c.add_argument("--size", type=float, help="orb diameter as a share of the frame width (0.34)")
        c.add_argument("--palette", choices=["ember", "amber", "rose", "gold", "arc", "nova", "void", "toxic"], help="(ember)")
        c.add_argument("--spill", type=float, help="light on the desk, 0 = none (1)")
        c.add_argument("--dim", type=float, help="how much the footage darkens while the orb burns (0.1)")
        c.add_argument("--ash", type=float, help="brightness of the unlit dust (0.15)")
        c.add_argument("--bloom", type=float, help="glow around the orb (1)")
        c.add_argument("--soften", type=float, help="blur in px to match the lens (0.5)")
        c.add_argument("--grain", type=float, help="grain relative to the footage's own (1)")
        c.add_argument("--seed", type=int, help="another number, another orb (7)")
        c.add_argument("--shape", choices=["orb", "veil", "threads"], help="veil: ribbons of dust travelling around an empty middle; threads: thin lines fanning out of a few knots that move on their own (orb)")
        c.add_argument("--tendrils", type=float, help="long arms of dust that reach out of the orb, 0..1 (0)")
        c.add_argument("--body", type=float, help="how solid the orb is, lower = you see through it; with threads, fewer and fainter lines (1)")
        c.add_argument("--ease", type=float, help="seconds of smoothing on --audio: 0 follows every hit, 0.5 and up is calm (0)")
        c.add_argument("--shadow", type=float, help="how dark the shadow on the desk is; its shape is cast by the dust itself (0.34)")
        if name == "render":
            c.add_argument("--timeline", default="-6:gather", help="seconds:event list; events: gather, hatch (slow, stays half-born), agitated, burst, dissolve, idle. "
                           "Negative times happen before the clip starts. Write it as --timeline='-6:gather 2:burst'")
            c.add_argument("--audio", help="a sound the orb moves to (starts with the clip; it is not added to the video)")
            c.add_argument("--layer", choices=["prores", "webm", "none"], default="prores", help="orb with alpha")
            c.add_argument("--lit", action="store_true", help="also write the footage with the orb's light but without the orb")
            c.add_argument("--samples", type=int, default=8, help="motion blur samples")
            c.add_argument("--shutter", type=float, default=0.5, help="shutter as a share of the frame time")
    sys.stdout.reconfigure(line_buffering=True)
    args = p.parse_args()
    try:
        args.fn(args)
    except ClipError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
