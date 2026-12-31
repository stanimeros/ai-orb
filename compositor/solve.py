"""Camera solve: sub-pixel KLT tracks → COLMAP on keyframes → pose of every frame against the 3D points."""
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import pycolmap

from .video import ClipError, read_frames

MAX_TRACKS = 1800
MAX_KEYFRAMES = 60
LK = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def track(plate, log=print):
    """Follow corners through the clip. Returns per-frame (ids, xy), sharpness and the frame size."""
    prev, ids, pts, frames, sharp = None, np.empty(0, int), np.empty((0, 2), np.float32), [], []
    next_id = 0
    for gray in read_frames(plate, "gray"):
        h, w = gray.shape
        sharp.append(cv2.Laplacian(cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), cv2.CV_32F).var())
        if prev is not None and len(pts):
            fwd, ok, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None, **LK)
            back, ok2, _ = cv2.calcOpticalFlowPyrLK(gray, prev, fwd, None, **LK)
            keep = (ok[:, 0] & ok2[:, 0]).astype(bool) & (np.linalg.norm(back - pts, axis=1) < 0.35)
            keep &= (fwd > 4).all(1) & (fwd[:, 0] < w - 5) & (fwd[:, 1] < h - 5)
            ids, pts = ids[keep], fwd[keep]
        if len(pts) < MAX_TRACKS * 0.85:
            mask = np.full(gray.shape, 255, np.uint8)
            for x, y in pts.astype(int):
                cv2.circle(mask, (int(x), int(y)), 12, 0, -1)
            new = cv2.goodFeaturesToTrack(gray, MAX_TRACKS - len(pts), 0.004, 12, mask=mask, blockSize=5)
            if new is not None:
                new = cv2.cornerSubPix(gray, new, (4, 4), (-1, -1), (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01))[:, 0]
                pts = np.vstack([pts, new])
                ids = np.concatenate([ids, np.arange(next_id, next_id + len(new))])
                next_id += len(new)
        frames.append((ids.copy(), pts.copy()))
        prev = gray
    if len(frames) < 10:
        raise ClipError("The clip is shorter than 10 frames.")
    # noise gives corners too, but they do not last: count the points that were already there 8 frames ago
    count = np.median([len(np.intersect1d(a[0], b[0])) for a, b in zip(frames, frames[8:])])
    log(f"  tracked {len(frames)} frames, {count:.0f} lasting points per frame")
    if count < 80:
        raise ClipError(
            f"Too few trackable details ({count:.0f} points per frame, 80 needed). The desk is probably too plain or too "
            "dark: put a keyboard, papers, books or a patterned mat in view, add light and film again.")
    return frames, np.array(sharp), (w, h)


def _common(a, b):
    _, i, j = np.intersect1d(a[0], b[0], assume_unique=True, return_indices=True)
    return i, j


def pick_keyframes(frames, width):
    """A new keyframe whenever the picture has moved enough, thinned to MAX_KEYFRAMES."""
    for step in (0.015, 0.025, 0.04, 0.07, 0.12, 0.2):
        keys = [0]
        for f in range(1, len(frames)):
            i, j = _common(frames[keys[-1]], frames[f])
            moved = np.median(np.linalg.norm(frames[keys[-1]][1][i] - frames[f][1][j], axis=1)) if len(i) else np.inf
            if moved > step * width or len(i) < 0.6 * len(frames[keys[-1]][0]) or f - keys[-1] >= max(15, len(frames) // 20):
                keys.append(f)
        if keys[-1] != len(frames) - 1:
            keys.append(len(frames) - 1)
        if len(keys) <= MAX_KEYFRAMES:
            break
    return keys


def parallax(frames, keys, focal, size):
    """Pixels of motion that no camera rotation can explain, for the best pair of keyframes; and the raw motion."""
    c = np.array(size) / 2
    best = moved = 0.0
    picks = keys[:: max(1, len(keys) // 14)]
    for n, a in enumerate(picks):
        for b in picks[n + 1:]:
            i, j = _common(frames[a], frames[b])
            if len(i) < 60:
                continue
            p, q = frames[a][1][i], frames[b][1][j]
            moved = max(moved, np.median(np.linalg.norm(p - q, axis=1)))
            ra, rb = (np.c_[(x - c) / focal, np.ones(len(x))] for x in (p, q))
            ra, rb = (x / np.linalg.norm(x, axis=1, keepdims=True) for x in (ra, rb))
            weight = np.ones(len(i))
            for _ in range(8):
                u, _, vt = np.linalg.svd((rb * weight[:, None]).T @ ra)
                R = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
                m = ra @ R.T
                err = np.linalg.norm(m[:, :2] / m[:, 2:] * focal + c - q, axis=1)
                weight = 1 / (1 + (err / (np.median(err) + 0.1)) ** 2)
            best = max(best, np.percentile(err, 70))
    return best, moved


def _map(frames, keys, size, focal):
    """Incremental structure from motion on the keyframes, fed with our tracks instead of SIFT matches.

    The focal length stays fixed while the model grows, because over a short move above a flat desk it would run away;
    the closing bundle adjustment then refines it on all the data at once.
    """
    w, h = size
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        db = pycolmap.Database.open(tmp / "db.db")
        cam = pycolmap.Camera.create_from_model_name(1, "SIMPLE_RADIAL", focal, w, h)
        cam.has_prior_focal_length = True
        rig = pycolmap.Rig(rig_id=1)
        db.write_camera(cam, use_camera_id=True)
        rig.add_ref_sensor(cam.sensor_id)
        db.write_rig(rig, use_rig_id=True)
        for n, f in enumerate(keys, 1):
            im = pycolmap.Image(name=f"{f:06d}", camera_id=1, image_id=n)
            db.write_image(im, use_image_id=True)
            frame = pycolmap.Frame(frame_id=n, rig_id=1)
            frame.add_data_id(im.data_id)
            db.write_frame(frame, use_frame_id=True)
            db.write_keypoints(n, frames[f][1].astype(np.float32) + 0.5)
        pairs = []
        for a in range(len(keys)):
            for b in range(a + 1, len(keys)):
                i, j = _common(frames[keys[a]], frames[keys[b]])
                if len(i) >= 40:
                    db.write_matches(a + 1, b + 1, np.c_[i, j].astype(np.uint32))
                    pairs.append(f"{keys[a]:06d} {keys[b]:06d}")
        db.close()
        (tmp / "pairs.txt").write_text("\n".join(pairs))
        pycolmap.verify_matches(tmp / "db.db", tmp / "pairs.txt")
        opts = pycolmap.IncrementalPipelineOptions()
        opts.num_threads = 3
        opts.random_seed = opts.mapper.random_seed = opts.triangulation.random_seed = 0
        opts.multiple_models = False
        opts.extract_colors = False
        opts.min_model_size = 5
        opts.ba_global_frames_ratio = opts.ba_global_points_ratio = 1.3
        opts.ba_refine_focal_length = opts.ba_refine_extra_params = False
        opts.mapper.abs_pose_refine_focal_length = opts.mapper.abs_pose_refine_extra_params = False
        maps = {}
        for angle in (8.0, 4.0, 2.0, 1.0):
            opts.mapper.init_min_tri_angle = angle
            opts.mapper.filter_min_tri_angle = opts.triangulation.min_angle = min(1.5, angle / 4)
            maps = pycolmap.incremental_mapping(tmp / "db.db", tmp, tmp, opts)
            maps = {k: m for k, m in maps.items() if m.num_points3D() >= 60}
            if maps:
                break
    if not maps:
        return None
    model = max(maps.values(), key=lambda m: m.num_reg_images())
    ba = pycolmap.BundleAdjustmentOptions()
    ba.refine_focal_length = ba.refine_extra_params = True
    ba.print_summary = False
    pycolmap.bundle_adjustment(model, ba)
    return model


@contextmanager
def _quiet():
    """COLMAP logs every step to stderr whatever its settings say."""
    saved, null = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 2)
    try:
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(null)


def _best_map(frames, keys, size):
    """Several starts, best one wins: above a flat desk a single start can settle in a mirrored or bent solution.

    The first three suit a phone's main camera; 2x and ultra wide are tried only if those fail.
    """
    def attempt(start):
        m = _map(frames, keys, size, start * max(size))
        if m is None or not 0.5 < m.cameras[1].params[0] / max(size) / start < 2 or abs(m.cameras[1].params[3]) > 0.15:
            return None
        return m.compute_mean_reprojection_error() * (len(keys) / m.num_reg_images()) ** 3, m

    best = None
    for starts in ((0.75, 0.9, 1.05), (1.6, 0.55)):
        with ThreadPoolExecutor(2) as pool:
            tried = [r for r in pool.map(attempt, starts) if r]
        best = min(tried + ([best] if best else []), key=lambda r: r[0], default=None)
        if best and best[0] < 0.9:
            break
    if best is None:
        return None
    again = attempt(best[1].cameras[1].params[0] / max(size))
    return min([best] + ([again] if again else []), key=lambda r: r[0])[1]


def project(X, R, t, K):
    """K = (f, cx, cy, k1). Pixel centres at integers, as OpenCV and the frames use them."""
    p = X @ R.T + t
    x = p[:, :2] / p[:, 2:]
    x = x * (1 + K[3] * (x ** 2).sum(1, keepdims=True))
    return x * K[0] + K[1:3]


def solve(plate, log=print):
    log("Tracking")
    frames, sharp, size = track(plate, log)
    keys = pick_keyframes(frames, size[0])
    shift, moved = parallax(frames, keys, 0.85 * max(size), size)
    need = 0.006 * size[0]
    log(f"  {len(keys)} keyframes, {moved:.0f} px of motion, {shift:.0f} px of it real parallax")
    if shift < need:
        why = ("The camera hardly moves" if moved < 0.02 * size[0] else "The camera only turns on the spot")
        raise ClipError(
            f"{why}: {shift:.1f} px of parallax, at least {need:.0f} px needed. Depth cannot be recovered from this. "
            "Move the phone itself sideways, 20-40 cm around the desk, instead of panning.")

    log("Solving")
    with _quiet():
        model = _best_map(frames, keys, size)
    if model is None:
        raise ClipError("The camera path could not be solved. Usual causes: motion blur, a mostly moving picture, "
                        "or too little sideways movement. Film slower, with more light and a longer sideways arc.")
    cam = model.cameras[1]
    f, cx, cy, k1 = cam.params
    K = np.array([f, cx - 0.5, cy - 0.5, k1])

    # 3D position of every track the keyframes triangulated
    where, errors = {}, []
    for im in model.images.values():
        if not im.has_pose:
            continue
        ids = frames[int(im.name)][0]
        for idx, p2 in enumerate(im.points2D):
            if p2.has_point3D():
                where[ids[idx]] = p2.point3D_id
    good = {t: model.points3D[p].xyz for t, p in where.items() if model.points3D[p].error < 1.5 and model.points3D[p].track.length() >= 3}

    # every frame, keyframe or not, is posed the same way against those points
    matrix = np.array([[f, 0, K[1]], [0, f, K[2]], [0, 0, 1.0]])
    dist = np.array([k1, 0, 0, 0.0])
    poses, residual, used = [], [], []
    guess = None
    for ids, pts in frames:
        sel = np.array([t in good for t in ids], bool)
        X, x = np.array([good[t] for t in ids[sel]]).reshape(-1, 3), pts[sel].astype(float)
        used.append((ids[sel], x))
        pose = None
        if len(X) >= 20:
            ok, rv, tv, inl = cv2.solvePnPRansac(X, x, matrix, dist, iterationsCount=200, reprojectionError=2.5, confidence=0.999,
                                                 flags=cv2.SOLVEPNP_SQPNP if guess is None else cv2.SOLVEPNP_ITERATIVE,
                                                 rvec=None if guess is None else guess[0].copy(), tvec=None if guess is None else guess[1].copy(),
                                                 useExtrinsicGuess=guess is not None)
            if ok and inl is not None and len(inl) >= max(20, 0.35 * len(X)):
                inl = inl[:, 0]
                for _ in range(2):  # refit on the tight core so that stragglers do not pull the pose
                    rv, tv = cv2.solvePnPRefineLM(X[inl], x[inl], matrix, dist, rv, tv)
                    err = np.linalg.norm(project(X, cv2.Rodrigues(rv)[0], tv[:, 0], K) - x, axis=1)
                    inl = np.flatnonzero(err < max(0.6, 2.5 * np.median(err)))
                pose, guess = (cv2.Rodrigues(rv)[0], tv[:, 0]), (rv, tv)
                residual.append(np.sqrt((err[inl] ** 2).mean()))
        poses.append(pose)
        errors.append(np.nan if pose is None else residual[-1])

    solved = np.array([p is not None for p in poses])
    share = solved.mean()
    if share < 0.6:
        raise ClipError(f"Only {share:.0%} of the frames could be solved. Film slower and keep the desk in view throughout, "
                        "or cut the clip with --start / --duration.")
    R, t = fill_gaps(poses)
    X = np.array([p.xyz for p in model.points3D.values() if p.error < 1.5 and p.track.length() >= 3])
    centers = -np.einsum("nji,nj->ni", R, t)
    depth = np.median(np.linalg.norm(X - np.median(centers, 0), axis=1))
    path = np.linalg.norm(np.ptp(centers, axis=0)) / depth
    blurred = sharp < 0.35 * np.median(sharp)
    stats = {
        "frames": len(frames), "keyframes": len(keys), "points": len(X), "solved_share": round(float(share), 4),
        "reprojection_rmse_px": round(float(np.nanmedian(errors)), 3), "worst_frame_rmse_px": round(float(np.nanmax(errors)), 3),
        "keyframe_bundle_error_px": round(float(model.compute_mean_reprojection_error()), 3),
        "parallax_px": round(float(shift), 1), "camera_travel_vs_depth": round(float(path), 3),
        "blurred_share": round(float(blurred.mean()), 3),
        "horizontal_fov_deg": round(float(np.degrees(2 * np.arctan(size[0] / 2 / f))), 1),
    }
    warnings = []
    if share < 0.97:
        warnings.append(f"{1 - share:.0%} of the frames were interpolated; check those moments.")
    if stats["reprojection_rmse_px"] > 1.2:
        warnings.append("High reprojection error: the orb may swim. Look for blur, refocusing or stabilisation in the clip.")
    if path < 0.06:
        warnings.append("Little sideways movement: the orb's depth is uncertain. A wider arc gives a firmer lock.")
    if blurred.mean() > 0.1:
        warnings.append(f"{blurred.mean():.0%} of the frames are motion-blurred. Film slower or with more light.")
    tracks = [(np.array([good[i] for i in ids]).reshape(-1, 3), x) for ids, x in used]
    return {"size": size, "K": K, "R": R, "t": t, "solved": solved, "points": X, "tracks": tracks, "stats": stats, "warnings": warnings}


def fill_gaps(poses):
    """Interpolate missing poses (slerp + linear camera centre); hold the first/last one at the ends."""
    known = [i for i, p in enumerate(poses) if p is not None]
    R, t = np.zeros((len(poses), 3, 3)), np.zeros((len(poses), 3))
    for i in range(len(poses)):
        a = max((k for k in known if k <= i), default=known[0])
        b = min((k for k in known if k >= i), default=known[-1])
        R[i], t[i] = between(*poses[a], *poses[b], 0 if a == b else (i - a) / (b - a))
    return R, t


def between(R0, t0, R1, t1, s):
    turn = cv2.Rodrigues(cv2.Rodrigues(R1 @ R0.T)[0] * s)[0]
    R = turn @ R0
    c = -(1 - s) * R0.T @ t0 - s * R1.T @ t1
    return R, -R @ c
