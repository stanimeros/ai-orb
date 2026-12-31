"""Ground-truth test: film a textured desk with a known virtual camera, solve the video, compare the orb's position.

    .venv/bin/python -m tests.synthetic [work_dir]
"""
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from compositor.anchor import frame_from_plane, place
from compositor.solve import project, solve
from compositor.video import ClipError, Writer

W, H, FPS = 1080, 1920, 30
K = np.array([1540.0, W / 2 - 0.5, H / 2 - 0.5, 0.0])
HEVC = ["-c:v", "libx265", "-preset", "fast", "-x265-params", "log-level=error:pools=4", "-b:v", "14M", "-tag:v", "hvc1", "-pix_fmt", "yuv420p"]


def texture(rng, base, contrast, n=900):
    img = np.zeros((n, n), np.float32)
    for s in (8, 24, 80, 260):
        img += cv2.resize(rng.normal(size=(s, s)).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC)
    img = np.repeat((base + contrast * img)[..., None], 3, 2) * rng.uniform(0.8, 1.1, 3)
    for _ in range(int(contrast * 3)):
        p = rng.integers(0, n, 2)
        cv2.rectangle(img, tuple(int(v) for v in p), tuple(int(v) for v in p + rng.integers(15, 120, 2)), rng.uniform(20, 235, 3).tolist(), -1)
    return np.clip(img, 0, 255).astype(np.float32)


def scene(rng, contrast):
    """Quads as (corner, edge u, edge v, texture); the desk is y = 0."""
    q = [([-6, -0.8, -3.2], [12, 0, 0], [0, 6, 0], texture(rng, 170, contrast)),
         ([-1.6, 0, -1], [3.2, 0, 0], [0, 0, 2], texture(rng, 150, contrast))]
    for x, z, s, h in ((-1.1, -0.6, 0.35, 0.3), (-0.4, -0.75, 0.5, 0.5), (0.5, -0.7, 0.4, 0.2), (1.0, -0.1, 0.3, 0.35), (-1.0, 0.25, 0.4, 0.08)):
        t = texture(rng, rng.uniform(60, 200), contrast)
        q += [([x, 0, z], [0, 0, s], [0, h, 0], t), ([x + s, 0, z], [0, 0, s], [0, h, 0], t),
              ([x, 0, z + s], [s, 0, 0], [0, h, 0], t), ([x, h, z], [s, 0, 0], [0, 0, s], t)]
    return [tuple(np.array(v, float) if i < 3 else v for i, v in enumerate(e)) for e in q]


def look(eye, at, roll):
    z = (at - eye) / np.linalg.norm(at - eye)
    x = np.cross(z, [0, 1, 0])
    x /= np.linalg.norm(x)
    R = cv2.Rodrigues(np.array([0, 0, roll]))[0] @ np.array([x, np.cross(z, x), z])
    return R, -R @ eye


def camera(s, kind, wobble):
    """s in 0..1. An arc around the desk with hand shake; or a pure pan."""
    n = [sum(a * np.sin(s * f + p) for a, f, p in w) for w in wobble]
    a = -0.35 + 0.7 * s
    eye = np.array([2.6 * np.sin(a), 1.25 + 0.15 * np.sin(3 * s), 2.6 * np.cos(a)]) + 0.02 * np.array(n[:3])
    if kind == "pan":
        eye = np.array([0, 1.25, 2.6])
        return look(eye, np.array([-0.5 + s, 0.2, -0.2]), 0.01 * n[5])
    return look(eye, np.array([0.1 * n[3] * 0.4, 0.15 + 0.04 * n[4], -0.2]), 0.01 * n[5])


def draw(quads, R, t, jitter):
    img = np.full((H, W, 3), 90, np.float32)
    m = np.array([[K[0], 0, K[1] + jitter[0]], [0, K[0], K[2] + jitter[1]], [0, 0, 1]])
    eye = -R.T @ t
    for c, u, v, tex in sorted(quads, key=lambda q: -np.linalg.norm(q[0] + q[1] / 2 + q[2] / 2 - eye) - (100 if abs(q[1][0]) > 3 else 0)):
        n = len(tex)
        hom = m @ np.c_[R @ u / n, R @ v / n, R @ c + t]
        img = cv2.warpPerspective(tex, hom, (W, H), dst=img, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
    return img


def film(path, seconds=4, kind="arc", contrast=28.0, noise=2.5, sub=4, empty=False):
    rng = np.random.default_rng(3)
    quads = [] if empty else scene(rng, contrast)
    wobble = [[(rng.normal() / f ** 0.8 * 3, f * seconds * 1.7, rng.uniform(0, 6)) for f in (1, 2.3, 4.1, 7)] for _ in range(6)]
    n = seconds * FPS
    poses = [camera(i / n, kind, wobble) for i in range(n)]

    def frame(i):
        r = np.random.default_rng(i)
        parts = [draw(quads, *camera((i + (k + 0.5) / sub * 0.4 - 0.2) / n, kind, wobble), ((k % 2) / 2 - 0.25, (k // 2) / 2 - 0.25)) for k in range(sub)]
        return np.clip(np.mean(parts, 0) + r.normal(0, noise, (H, W, 3)), 0, 255).astype(np.uint8)

    out = Writer(path, (W, H), FPS, "rgb24", HEVC)
    with ThreadPoolExecutor(5) as pool:
        for img in pool.map(frame, range(n)):
            out.write(img)
    out.close()
    return poses


def check(work, name, limit, **kw):
    poses = film(work / f"{name}.mp4", **kw)
    s = solve(work / f"{name}.mp4", log=lambda *_: None)
    ref, height, size = 40, 1.1, 0.3
    R, t = poses[ref]
    desk = project(np.array([[0.15, 0.0, 0.1]]), R, t, K)[0]
    true = frame_from_plane(np.array([0, 1.0, 0]), np.zeros(3), desk, R, t, K, W, height, size)
    ours, support = place(s, desk, ref, height, size)
    where = np.array([project(ours["center"][None], s["R"][i], s["t"][i], s["K"])[0] for i in range(len(poses))])
    truth = np.array([project(true["center"][None], *p, K)[0] for p in poses])
    span = lambda a, R, t, f: a["radius"] * f / (R @ a["center"] + t)[2]
    scale = [span(ours, s["R"][i], s["t"][i], s["K"][0]) / span(true, *poses[i], K[0]) for i in range(len(poses))]
    tilt = np.degrees(np.arccos(np.clip((s["R"][ref] @ ours["basis"][1]) @ (R @ [0, 1.0, 0]), -1, 1)))
    err = np.linalg.norm(where - truth, axis=1)
    jitter = np.sqrt((np.diff(where - truth, axis=0) ** 2).sum(1).mean())
    print(f"{name}: {s['stats']['solved_share']:.0%} solved, reprojection {s['stats']['reprojection_rmse_px']} px, "
          f"focal {s['K'][0]:.0f} (true {K[0]:.0f}), up off by {tilt:.2f} deg, {support} points on the desk\n"
          f"  orb centre error median {np.median(err):.2f}, 95% {np.percentile(err, 95):.2f}, max {err.max():.2f} px; jitter {jitter:.3f} px; "
          f"size error {np.abs(np.array(scale) - 1).max():.2%}; the orb travels {np.ptp(truth, axis=0).round()} px", flush=True)
    assert err.max() < limit and jitter < 0.5, "the orb does not stay put"


def main():
    work = Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp())
    work.mkdir(parents=True, exist_ok=True)
    check(work, "arc", 1.5)
    check(work, "faint", 6.0, contrast=5.0, noise=5.0)
    for name, kw in (("pan", dict(kind="pan")), ("plain", dict(empty=True))):
        film(work / f"{name}.mp4", seconds=2, sub=1, **kw)
        try:
            solve(work / f"{name}.mp4", log=lambda *_: None)
        except ClipError as e:
            print(f"{name}: refused as it should be: {e}")
        else:
            raise AssertionError(f"{name} clip should have been refused")


if __name__ == "__main__":
    main()
