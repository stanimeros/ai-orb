"""Where the orb lives: a desk plane from the point cloud, a spot on it, a height and a size.

Everything the user gives is relative to the picture, because a single moving camera cannot know metres:
the spot is a pixel, the size a share of the frame width, the height a number of orb diameters.
"""
import cv2
import numpy as np

from .solve import project
from .video import ClipError


def _ray(xy, R, t, K):
    m = np.array([[K[0], 0, K[1]], [0, K[0], K[2]], [0, 0, 1.0]])
    x = cv2.undistortPoints(np.array([[xy]], float), m, np.array([K[3], 0, 0, 0.0]))[0, 0]
    d = R.T @ np.array([x[0], x[1], 1.0])
    return -R.T @ t, d / np.linalg.norm(d)


def find_plane(points, xy, R, t, K, width, rng_seed=0):
    """The plane under pixel `xy`: RANSAC on nearby points, then a refit on everything that agrees."""
    cam = points @ R.T + t
    front = cam[:, 2] > 0
    X = points[front]
    away = np.linalg.norm(project(X, R, t, K) - xy, axis=1)
    depth = np.median(cam[front][np.argsort(away)[:40], 2])
    eye = -R.T @ t
    # a surface something can float above faces up in the picture, or towards a camera looking down at it
    up_hint = R.T @ np.array([0, -1.0, -0.6])
    up_hint /= np.linalg.norm(up_hint)
    rng = np.random.default_rng(rng_seed)
    best = None
    for radius in (0.25, 0.4, 0.6, 1.0):
        near = np.flatnonzero((away < radius * width) & (abs(cam[front][:, 2] - depth) < 0.6 * depth))
        if len(near) < 40:
            continue
        P, w = X[near], np.exp(-((away[near] / (0.5 * radius * width)) ** 2) / 2)
        for _ in range(1500):
            a, b, c = P[rng.choice(len(P), 3, replace=False)]
            n = np.cross(b - a, c - a)
            size = np.linalg.norm(n)
            if size < 1e-4 * depth ** 2:
                continue
            n /= size
            n *= np.sign(n @ (eye - a)) or 1
            if n @ up_hint < 0.6:
                continue
            hit = np.exp(-((P - a) @ n / (0.004 * depth)) ** 2 / 2)
            score = (hit * w).sum() / w.sum()
            if best is None or score > best[0]:
                best = (score, n, a)
        if best and best[0] > 0.25:
            break
    if best is None:
        raise ClipError("No surface found under --desk. Pick a spot with visible detail around it (mat, keyboard, papers).")
    _, n, o = best
    for tol in (0.012, 0.008, 0.006, 0.006):
        on = (abs((X - o) @ n) < tol * depth) & (away < 1.0 * width)
        if on.sum() < 12:
            break
        o = X[on].mean(0)
        m = np.linalg.svd(X[on] - o, full_matrices=False)[2][2]
        n = m * np.sign(m @ n)
    return n, o, int(on.sum())


def place(solved, desk, frame, height, size):
    """→ orb frame: X_orb = B (X - center) / radius, +Y up, the desk `floor` radii below the centre."""
    R, t, K, (w, _) = solved["R"][frame], solved["t"][frame], solved["K"], solved["size"]
    n, o, support = find_plane(solved["points"], np.array(desk, float), R, t, K, w)
    return frame_from_plane(n, o, desk, R, t, K, w, height, size), support


def frame_from_plane(n, o, desk, R, t, K, width, height, size):
    eye, d = _ray(desk, R, t, K)
    if d @ n > -0.02:
        raise ClipError("--desk points at or above the horizon of the desk plane. Pick a pixel on the desk itself.")
    spot = eye + d * (((o - eye) @ n) / (d @ n))
    radius = size * width / 2 / K[0] * (R @ spot + t)[2]
    for _ in range(20):  # the size is meant at the orb, which floats closer to the camera than the desk below it
        center = spot + n * height * 2 * radius
        radius = size * width / 2 / K[0] * (R @ center + t)[2]
    x = R.T @ np.array([1.0, 0, 0])
    x -= n * (x @ n)
    x /= np.linalg.norm(x)
    return {"center": center, "radius": float(radius), "basis": np.array([x, n, np.cross(x, n)]),
            "floor": float(2 * height), "spot": spot}


def orb_camera(anchor, R, t, K, size):
    """OpenGL view and projection for the orb's own frame, with lens distortion absorbed at the orb's position."""
    w, h = size
    B, C, r = anchor["basis"], anchor["center"], anchor["radius"]
    Rv, tv = R @ B.T, (R @ C + t) / r
    flip = np.diag([1.0, -1.0, -1.0])
    view = np.eye(4)
    view[:3, :3], view[:3, 3] = flip @ Rv, flip @ tv
    x = tv[:2] / max(tv[2], 1e-6)
    dx, dy = K[0] * K[3] * (x @ x) * x if tv[2] > 0 else (0, 0)
    f, cx, cy, near, far = K[0], K[1] + 0.5 + dx, K[2] + 0.5 + dy, 0.05, 500.0
    proj = np.array([[2 * f / w, 0, 1 - 2 * cx / w, 0], [0, 2 * f / h, 2 * cy / h - 1, 0],
                     [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)], [0, 0, -1.0, 0]])
    return view, proj


def slip(solved, anchor, spread=0.22):
    """How far the solve misses the real picture around the spot under the orb, per frame, in pixels (x, y)."""
    out = np.full((len(solved["R"]), 2), np.nan)
    for i, (X, x) in enumerate(solved["tracks"]):
        if len(X) < 12:
            continue
        R, t, K = solved["R"][i], solved["t"][i], solved["K"]
        at = project(anchor["spot"][None], R, t, K)[0]
        e = x - project(X, R, t, K)
        w = np.exp(-(np.linalg.norm(x - at, axis=1) / (spread * solved["size"][0])) ** 2 / 2) * (np.linalg.norm(e, axis=1) < 4)
        if w.sum() > 3:
            out[i] = (e * w[:, None]).sum(0) / w.sum()
    return out
