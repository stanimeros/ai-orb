"""Render the orb with the solved camera in headless Chromium and lay it into the footage."""
import collections
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import sync_playwright

from .anchor import orb_camera
from .solve import between
from .sound import listen
from .video import H264, PRORES, VP9, ClipError, Writer, read_frames

DIST = Path(__file__).parent.parent / "web" / "dist"
GAMMA = 2.2


class OrbRenderer:
    """The simulator's renderer, one frame at a time. Use as a context manager."""

    def __init__(self, size, timeline, floor, palette="ember", ambient=(1, 1, 1), ash=0.15, bloom=1.0, count=None, seed=7, audio=None, tendrils=0.0, body=1.0, shape="orb", ease=0.0):
        if not (DIST / "index.html").exists():
            raise ClipError("The web part is not built. Run ./setup.sh first.")
        events = [(float(t), kind) for t, kind in (e.split(":") for e in timeline.replace(",", " ").split())]
        self.lead = max(0.0, -min(t for t, _ in events))  # events before 0 happen before the clip starts
        self.setup = dict(width=size[0], height=size[1], floor=floor, ambient=list(ambient), ash=ash, bloom=bloom, tendrils=tendrils, body=body, shape=shape,
                          sound=listen(audio, self.lead, ease) if audio else None,
                          timeline=" ".join(f"{t + self.lead}:{kind}" for t, kind in events))
        self.query = f"offline&palette={palette}&seed={seed}" + (f"&count={count}" if count else "")
        self.size, self.frames = size, {}

    def __enter__(self):
        frames = self.frames

        class Handler(SimpleHTTPRequestHandler):
            def __init__(self, *a):
                super().__init__(*a, directory=str(DIST))

            def log_message(self, *_):
                pass

            def do_POST(self):
                frames[int(self.path.rsplit("/", 1)[1])] = self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(204)
                self.end_headers()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.pw = sync_playwright().start()
        try:
            self.browser = self.pw.chromium.launch(channel="chromium", headless=True, args=["--use-angle=metal", "--enable-gpu", "--js-flags=--expose-gc"])
        except Exception as e:
            self.pw.stop()
            raise ClipError(f"Could not start Chromium, run ./setup.sh: {e}")
        self.page = self.browser.new_page()
        self.errors = []
        self.page.on("pageerror", lambda e: self.errors.append(str(e)))
        self.page.goto(f"http://127.0.0.1:{self.server.server_port}/?{self.query}")
        self.page.wait_for_function("window.orbReady")
        gpu = self.page.evaluate("s => orbSetup(s)", self.setup)
        self.cast = self.page.evaluate("orbCast")
        if "SwiftShader" in gpu:
            print("warning: Chromium is rendering without the GPU, this will be slow")
        return self

    def __exit__(self, *_):
        self.browser.close()
        self.pw.stop()
        self.server.shutdown()

    def frame(self, key, samples):
        """samples: [(seconds, view, proj)] → premultiplied RGBA uint8, and the light the orb gives off with the shadow it casts."""
        payload = [{"t": t + self.lead, "view": v.ravel().tolist(), "proj": p.ravel().tolist()} for t, v, p in samples]
        light = self.page.evaluate("([i, s]) => orbFrame(i, s)", [key, payload])
        if key not in self.frames:
            raise ClipError(f"The orb page failed: {self.errors[-1:] or 'no pixels received'}")
        w, h = self.size
        data, n = np.frombuffer(self.frames.pop(key), np.uint8), self.cast["size"]
        light["shade"] = data[w * h * 4:].reshape(n, n, 4)[..., 0].astype(np.float32) / 255  # rows: z, columns: x
        light["reach"] = self.cast["reach"]
        return data[:w * h * 4].reshape(h, w, 4), light


class Compositor:
    """Puts one orb frame over one footage frame. Everything here is display-referred, like any video editor."""

    def __init__(self, solved, anchor, first_frames, spill=1.0, dim=0.1, soften=0.5, grain=1.0, shadow=0.34):
        self.s, self.a = solved, anchor
        self.spill, self.dim, self.soften, self.shadow = spill, dim, soften, shadow
        w, h = solved["size"]
        gray = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) for f in first_frames])
        # sensor noise left in the footage, from the fine residue of flat areas; and its black level
        fine = np.abs(cv2.Laplacian(gray[0], cv2.CV_32F))
        self.grain = grain * float(np.clip(np.percentile(fine, 35) / 2.6, 0.4, 6)) / 255
        self.black = float(np.percentile(gray, 0.5)) / 255
        rng = np.random.default_rng(1)
        noise = cv2.GaussianBlur(rng.normal(size=(h + 256, w + 256)).astype(np.float32), (0, 0), 0.7)
        self.noise = (noise / noise.std())[..., None]
        K = solved["K"]

        def rays(step):
            ys, xs = np.mgrid[0:h:step, 0:w:step].astype(np.float32) + (step - 1) / 2
            return np.stack([(xs - K[1]) / K[0], (ys - K[2]) / K[0], np.ones_like(xs)], -1).astype(np.float32)
        self.rays, self.fine_rays = rays(8), rays(2)

    def _desk(self, i, rays):
        """Where each ray of frame i meets the desk, in the orb's frame → (eye, directions, points)."""
        R, t, B, C, r = self.s["R"][i], self.s["t"][i], self.a["basis"], self.a["center"], self.a["radius"]
        eye = B @ (-R.T @ t - C) / r
        d = rays @ (R @ B.T).astype(np.float32)
        k = np.where(d[..., 1] < -1e-3, (-self.a["floor"] - eye[1]) / np.minimum(d[..., 1], -1e-3), 1e4)
        return eye, d, eye + d * k[..., None]

    def _shadow(self, i, light):
        """What is left of the room's light on the desk: the shadow of the dust itself, line by line."""
        _, d, p = self._desk(i, self.fine_rays)
        n, reach = len(light["shade"]), light["reach"]
        at = lambda v: np.clip((v / reach + 1) / 2 * n - 0.5, -10, n + 10).astype(np.float32)
        shade = cv2.remap(light["shade"], at(p[..., 0]), at(p[..., 2]), cv2.INTER_LINEAR, borderValue=0)
        edge = np.clip((reach - np.hypot(p[..., 0], p[..., 2])) / (0.3 * reach), 0, 1)
        return (1 - self.shadow * shade * edge * (d[..., 1] < -1e-3)).astype(np.float32)

    def _relight(self, i, light):
        """Light the orb throws on the desk, and a camera that stops down a little for it."""
        eye, d, p = self._desk(i, self.rays)
        floor = self.a["floor"]
        r2 = (p ** 2).sum(-1)
        near = np.linalg.norm(np.cross(eye, d), axis=-1) / np.linalg.norm(d, axis=-1)  # passing distance: haze on what is behind
        gain = self.spill * light["light"] * (1.3 * (floor * floor / r2) ** 1.5 * min(1.0, 2.2 / floor) + 0.10 / (1 + near ** 2))
        tint = 0.5 * np.array(light["warm"]) + 0.3 * np.array(light["hot"]) + 0.2 * np.array(light["cool"])
        formed = min(1.0, light["light"])
        under = np.exp(-((p[..., 0] ** 2 + p[..., 2] ** 2) / 1.3) ** 1.4) * (d[..., 1] < -1e-3)
        # its own light falls around the shadow, not into it: the shadow must not come and go with the glow
        solid = min(1.0, light["form"] * 1.15) ** 2
        glow = 1 + (gain * (1 - min(1.0, 2 * self.shadow) * solid * under))[..., None] * tint
        m = (1 - self.dim * formed) * glow
        return m.astype(np.float32)

    def _shock(self, plate, i, age):
        """The air bends where a burst's shock front passes."""
        if not 0 < age < 0.9:
            return plate
        X = self.s["R"][i] @ self.a["center"] + self.s["t"][i]
        w, h = self.s["size"]
        c, unit = X[:2] / X[2] * self.s["K"][0] + self.s["K"][1:3], self.a["radius"] / X[2] * self.s["K"][0]
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        dx, dy = xs - c[0], ys - c[1]
        d = np.sqrt(dx * dx + dy * dy) + 1e-3
        front = unit * (0.9 + 4 * (1 - np.exp(-age * 2.1)))
        push = 0.14 * unit * np.exp(-age * 4) * np.exp(-(((d - front) / (0.28 * unit)) ** 2))
        return cv2.remap(plate, (xs - dx / d * push).astype(np.float32), (ys - dy / d * push).astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    def __call__(self, i, plate, orb, light):
        """→ (composite RGB, straight-alpha layer RGBA, relit footage RGB), all uint8."""
        w, h = self.s["size"]
        lit = (self._shock(plate, i, light["burstAge"]).astype(np.float32) / 255) ** GAMMA
        lit *= cv2.resize(self._relight(i, light), (w, h), interpolation=cv2.INTER_LINEAR)
        lit *= cv2.resize(self._shadow(i, light), (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
        peak = lit.max(-1, keepdims=True)
        lit /= np.maximum(1, peak) ** 0.8  # keep the colour of the light on a white desk instead of clipping it
        lit = np.minimum(lit, 1) ** (1 / GAMMA)

        o = orb.astype(np.float32) / 255
        if self.soften > 0:
            o = cv2.GaussianBlur(o, (0, 0), self.soften)
        rgb, cover = o[..., :3], o[..., 3:]
        rgb = rgb + self.black * cover * (1 - rgb)
        # Glow needs coverage too, or it could not live in a normal alpha layer. Same maths in our mp4 and in an editor.
        alpha = np.maximum(cover, rgb.max(-1, keepdims=True))
        y, x = (np.random.default_rng(i).integers(0, 256, 2))
        out = lit * (1 - alpha) + np.clip(rgb + self.noise[y:y + h, x:x + w] * self.grain * alpha, 0, 1)
        # the layer stays free of grain, which would only bloat it
        layer = np.concatenate([rgb / np.maximum(alpha, 1e-4), alpha], -1)
        return tuple((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8) for a in (out, layer, lit))


def samples_at(solved, anchor, i, fps, count, shutter):
    """Camera and time at `count` moments while the shutter of frame i was open."""
    R, t, n = solved["R"], solved["t"], len(solved["R"])
    out = []
    for k in range(count):
        s = ((k + 0.5) / count - 0.5) * shutter
        j = min(max(i + (1 if s > 0 else -1), 0), n - 1)
        pose = between(R[i], t[i], R[j], t[j], abs(s)) if s else (R[i], t[i])
        out.append(((i + s) / fps, *orb_camera(anchor, *pose, solved["K"], solved["size"])))
    return out


def ambient_near(plate, xy, reach=0.3):
    """Average light of the room around the desk spot, linear."""
    r = int(plate.shape[1] * reach)
    x, y = int(xy[0]), int(xy[1])
    patch = plate[max(0, y - r):y + r, max(0, x - r):x + r].reshape(-1, 3).astype(np.float32) / 255
    return (patch ** GAMMA).mean(0).tolist()


def render(plate, solved, anchor, fps, out_dir, orb, comp, layer="prores", lit=False, samples=8, shutter=0.5, log=print):
    out_dir = Path(out_dir)
    n, size = len(solved["R"]), solved["size"]
    writers = {"out": Writer(out_dir / "composite.mp4", size, fps, "rgb24", H264, audio_from=plate)}
    if layer == "prores":
        writers["layer"] = Writer(out_dir / "orb_layer.mov", size, fps, "rgba", PRORES)
    elif layer == "webm":
        writers["layer"] = Writer(out_dir / "orb_layer.webm", size, fps, "rgba", VP9)
    if lit:
        writers["lit"] = Writer(out_dir / "footage_lit.mp4", size, fps, "rgb24", H264, audio_from=plate)

    def write(done):
        for name, img in zip(("out", "layer", "lit"), done):
            if name in writers:
                writers[name].write(img)

    # Chromium renders the next frame while a few threads composite the previous ones, in order
    with orb, ThreadPoolExecutor(3) as pool:
        queue = collections.deque()
        for i, frame in enumerate(read_frames(plate)):
            if i >= n:
                break
            rgba, light = orb.frame(i, samples_at(solved, anchor, i, float(fps), samples, shutter))
            queue.append(pool.submit(comp, i, frame, rgba, light))
            if len(queue) > 4:
                write(queue.popleft().result())
            if i % 30 == 29:
                log(f"  {i + 1}/{n} frames")
        while queue:
            write(queue.popleft().result())
    for w in writers.values():
        w.close()
    return [w.out for w in writers.values()]


def preview(plate, solved, anchor, ref, out, orb, comp, desk):
    """The formed orb on four moments of the clip, with the desk grid it stands over."""
    n = len(solved["R"])
    picks = sorted({0, ref, n // 2, n - 1})
    tiles = []
    with orb:
        for i, frame in enumerate(read_frames(plate)):
            if i not in picks:
                continue
            _, view, proj = samples_at(solved, anchor, i, 30, 1, 0)[0]
            rgba, light = orb.frame(i, [(0.0, view, proj)])
            img = comp(i, frame, rgba, light)[0].copy()
            draw_grid(img, solved, anchor, i)
            cv2.putText(img, f"frame {i}" + (" (--frame)" if i == ref else ""), (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
            tiles.append(cv2.resize(img, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA))
    cv2.imwrite(str(out), cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])


def draw_grid(img, solved, anchor, i):
    R, t = solved["R"][i], solved["t"][i]

    def px(p):
        X = R @ (anchor["center"] + anchor["basis"].T @ np.array([p[0], -anchor["floor"], p[1]]) * anchor["radius"]) + t
        return None if X[2] < 0.02 else (X[:2] / X[2] * solved["K"][0] + solved["K"][1:3])

    for k in range(-3, 4):
        for a, b in (((k, -3), (k, 3)), ((-3, k), (3, k))):
            p, q = px(a), px(b)
            if p is not None and q is not None and max(abs(p).max(), abs(q).max()) < 2e4:
                cv2.line(img, tuple(int(v) for v in p), tuple(int(v) for v in q), (90, 220, 255), 2 if k else 4, cv2.LINE_AA)
    p = px((0, 0))
    if p is not None:
        cv2.circle(img, tuple(int(v) for v in p), 12, (255, 60, 60), 4, cv2.LINE_AA)
