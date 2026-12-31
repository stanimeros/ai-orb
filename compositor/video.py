"""Reading phone footage: probe, HDR → SDR, constant frame rate, raw frame pipes."""
import json
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np


class ClipError(Exception):
    """A problem with the footage, worded for the person who shot it."""


def run(cmd):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode:
        raise ClipError(f"{cmd[0]} failed:\n{r.stderr.strip()[-1200:]}")
    return r.stdout


def probe(path):
    if not Path(path).exists():
        raise ClipError(f"No such file: {path}")
    info = json.loads(run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path]))
    video = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    if not video:
        raise ClipError(f"{path} has no video stream.")
    turn = next((abs(int(s["rotation"])) for s in video.get("side_data_list", []) if "rotation" in s), 0)
    w, h = video["width"], video["height"]
    if turn % 180:
        w, h = h, w
    # Phones record variable frame rate around a nominal one; keep the nominal rate.
    avg, fps = float(Fraction(video["avg_frame_rate"])), Fraction(video["r_frame_rate"])
    if abs(float(fps) - avg) > 0.02 * avg:
        rates = [Fraction(n) for n in ("24000/1001", "24", "25", "30000/1001", "30", "50", "60000/1001", "60", "120")]
        fps = min(rates, key=lambda r: abs(float(r) - avg))
    return {
        "width": w, "height": h, "fps": fps, "transfer": video.get("color_transfer", ""),
        "audio": any(s["codec_type"] == "audio" for s in info["streams"]),
        "duration": float(info["format"]["duration"]),
    }


def _hdr_lut(path, transfer, n=48):
    """3D LUT from HLG or PQ BT.2020 to SDR BT.709, following the curve macOS uses for SDR exports."""
    g = np.linspace(0, 1, n)
    b, gr, r = np.meshgrid(g, g, g, indexing="ij")
    e = np.stack([r, gr, b], -1).reshape(-1, 3)
    if transfer == "smpte2084":
        p = e ** (1 / 78.84375)
        nits = 10000 * (np.maximum(p - 0.8359375, 0) / (18.8515625 - 18.6875 * p)) ** (1 / 0.1593017578125)
    else:
        a, bb, c = 0.17883277, 0.28466892, 0.55991073
        scene = np.where(e <= 0.5, e * e / 3, (np.exp((e - c) / a) + bb) / 12)
        luma = scene @ [0.2627, 0.678, 0.0593]
        nits = 1000 * np.maximum(luma, 1e-6)[:, None] ** 0.2 * scene
    to709 = np.array([[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]])
    out = np.clip(nits @ to709.T / 1000, 0, 1) ** (1 / 3)
    np.savetxt(path, out, fmt="%.6f", header=f"LUT_3D_SIZE {n}", comments="")


def make_plate(src, out, start=0.0, duration=None, short_side=1080):
    """Upright, SDR, constant frame rate copy of the clip. Every later step reads this file."""
    info = probe(src)
    scale = min(1.0, short_side / min(info["width"], info["height"]))
    w, h = (int(round(info[k] * scale / 2)) * 2 for k in ("width", "height"))
    if info["transfer"] in ("arib-std-b67", "smpte2084"):
        lut = Path(out).with_suffix(".cube")
        _hdr_lut(lut, info["transfer"])
        color = (f"scale={w}:{h}:flags=lanczos:in_color_matrix=bt2020:in_range=tv:out_range=pc,format=gbrp16le,"
                 f"lut3d=file='{lut}':interp=tetrahedral,setparams=color_primaries=bt709:color_trc=bt709:colorspace=gbr,")
    else:
        color = f"scale={w}:{h}:flags=lanczos,"
    color += "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709"
    cut = ["-ss", start] + (["-t", duration] if duration else [])
    run(["ffmpeg", "-v", "error", "-y", *cut, "-i", src, "-map", "0:v:0", "-map", "0:a:0?",
         "-vf", color, "-fps_mode", "cfr", "-r", info["fps"], "-c:v", "libx264", "-preset", "veryfast", "-crf", "10",
         "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", out])
    if Path(out).with_suffix(".cube").exists():
        Path(out).with_suffix(".cube").unlink()
    return probe(out)


def read_frames(path, pix_fmt="rgb24"):
    """Yield every frame as a uint8 array (H×W×3, or H×W for gray)."""
    info = probe(path)
    shape = (info["height"], info["width"]) + (() if pix_fmt == "gray" else (3,))
    size = int(np.prod(shape))
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", pix_fmt, "-"],
                         stdout=subprocess.PIPE, bufsize=size)
    try:
        while len(buf := p.stdout.read(size)) == size:
            yield np.frombuffer(buf, np.uint8).reshape(shape)
    finally:
        p.kill()
        p.wait()


class Writer:
    """Raw frames in, encoded file out."""

    def __init__(self, out, size, fps, pix_fmt, codec, audio_from=None):
        w, h = size
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", pix_fmt, "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
        if audio_from:
            cmd += ["-i", str(audio_from), "-map", "0:v", "-map", "1:a?", "-c:a", "copy"]
        cmd += ["-vf", "scale=out_color_matrix=bt709:out_range=tv", *codec,
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", str(out)]
        self.out = out
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame):
        self.p.stdin.write(frame.tobytes())

    def close(self):
        self.p.stdin.close()
        if self.p.wait():
            raise ClipError(f"Encoding {self.out} failed.")


H264 = ["-c:v", "libx264", "-preset", "medium", "-crf", "15", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
PRORES = ["-c:v", "prores_ks", "-profile:v", "4444", "-qscale:v", "14", "-alpha_bits", "8", "-pix_fmt", "yuva444p10le", "-vendor", "apl0"]
VP9 = ["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-crf", "18", "-b:v", "0", "-deadline", "realtime", "-cpu-used", "5", "-row-mt", "1"]
