"""ffmpeg / Pillow I/O. Everything streams: images are decoded once, video one GOP at a time
through raw pipes, audio as float32 PCM. Nothing is written next to the output (no sidecars);
scratch files live in a TemporaryDirectory that is removed when the call returns."""
from __future__ import annotations

import io
import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"


def have_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def run(cmd: List[str], input: Optional[bytes] = None) -> bytes:
    p = subprocess.run(cmd, input=input, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise RuntimeError(f"{Path(cmd[0]).name} failed ({p.returncode}): {p.stderr.decode(errors='replace')[-800:]}")
    return p.stdout


def probe(path) -> Dict:
    out = run([FFPROBE, "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)])
    return json.loads(out)


# ----------------------------------------------------------------------------- images

@dataclass
class ImageInfo:
    format: str                       # "JPEG", "PNG", "WEBP", ...
    size: Tuple[int, int]
    qtables: Optional[Dict] = None    # JPEG quantisation tables of the source
    subsampling: Optional[int] = None
    icc: Optional[bytes] = None


def read_image(path) -> Tuple[np.ndarray, ImageInfo]:
    with Image.open(path) as im:
        fmt = im.format or "PNG"
        info = ImageInfo(fmt, im.size, icc=im.info.get("icc_profile"))
        if fmt == "JPEG":
            info.qtables = getattr(im, "quantization", None)
            try:
                from PIL import JpegImagePlugin
                info.subsampling = JpegImagePlugin.get_sampling(im)
            except Exception:
                info.subsampling = None
        im = ImageOps.exif_transpose(im)
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
    return rgb, info


def encode_image(rgb: np.ndarray, info: ImageInfo, fmt: Optional[str] = None, quality: Optional[int] = None) -> bytes:
    """Codec-aware output: a JPEG source is re-encoded with *its own* quantisation tables and
    chroma subsampling, so the protected file is quantised on the same grid as the original
    (no double-quantisation drift, file size stays within a few percent). Lossless sources
    stay lossless. EXIF is dropped (orientation is already applied to the pixels)."""
    fmt = (fmt or info.format or "PNG").upper()
    im = Image.fromarray(rgb)
    buf = io.BytesIO()
    kw = {"icc_profile": info.icc} if info.icc else {}
    if fmt in ("JPEG", "JPG", "MPO"):
        if quality is None and info.qtables:
            kw.update(qtables=info.qtables)
            if info.subsampling is not None and info.subsampling >= 0:
                kw.update(subsampling=info.subsampling)
        else:
            kw.update(quality=int(quality or 95), subsampling=2)
        im.save(buf, "JPEG", optimize=True, **kw)
    elif fmt == "WEBP":
        im.save(buf, "WEBP", lossless=quality is None, quality=int(quality or 100), **kw)
    elif fmt in ("TIFF", "BMP"):
        im.save(buf, fmt, **kw)
    else:
        im.save(buf, "PNG", optimize=True, **kw)
    return buf.getvalue()


# ----------------------------------------------------------------------------- audio

def audio_params(meta: Dict) -> Optional[Dict]:
    for s in meta.get("streams", []):
        if s.get("codec_type") == "audio":
            return {"sr": int(s.get("sample_rate", 44100)), "channels": int(s.get("channels", 1)),
                    "codec": s.get("codec_name"), "bit_rate": int(s.get("bit_rate") or meta.get("format", {}).get("bit_rate") or 0)}
    return None


def read_audio(path, sr: Optional[int] = None, mono: bool = False) -> Tuple[np.ndarray, int]:
    """Decode the first audio stream to float32 (n, channels). ``sr`` resamples (ffmpeg soxr)."""
    meta = probe(path)
    p = audio_params(meta)
    if p is None:
        raise ValueError(f"{path} has no audio stream")
    ch = 1 if mono else p["channels"]
    rate = sr or p["sr"]
    cmd = [FFMPEG, "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", str(ch), "-ar", str(rate),
           "-f", "f32le", "-acodec", "pcm_f32le", "-"]
    data = np.frombuffer(run(cmd), dtype=np.float32).reshape(-1, ch)
    return data.copy(), rate


AUDIO_CODECS = {  # container -> (ffmpeg encoder, default bitrate or None for lossless)
    ".wav": ("pcm_s16le", None), ".flac": ("flac", None), ".mp3": ("libmp3lame", 192000),
    ".m4a": ("aac", 192000), ".aac": ("aac", 192000), ".ogg": ("libvorbis", 192000),
    ".opus": ("libopus", 128000), ".webm": ("libopus", 128000),
}


def write_audio(path, x: np.ndarray, sr: int, codec: Optional[str] = None, bit_rate: int = 0) -> None:
    """Encode float32 (n, ch) to ``path``; format from the extension, bitrate matched to the
    source when given (never above the source, so the file does not grow)."""
    ext = Path(path).suffix.lower()
    enc, default_br = AUDIO_CODECS.get(ext, ("pcm_s16le", None))
    cmd = [FFMPEG, "-v", "error", "-y", "-f", "f32le", "-ar", str(sr), "-ac", str(x.shape[1]), "-i", "-",
           "-c:a", enc]
    if default_br:
        br = bit_rate or default_br
        cmd += ["-b:a", str(int(br))]
    if enc == "libopus" and sr not in (8000, 12000, 16000, 24000, 48000):
        cmd += ["-ar", "48000"]
    cmd += [str(path)]
    run(cmd, input=np.ascontiguousarray(x, dtype=np.float32).tobytes())


# ----------------------------------------------------------------------------- video

@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    fps_str: str
    n_frames: Optional[int]
    has_audio: bool
    audio: Optional[Dict] = None
    codec: str = "h264"
    bit_rate: int = 0
    meta: Dict = field(default_factory=dict)


def video_info(path) -> VideoInfo:
    meta = probe(path)
    v = next(s for s in meta["streams"] if s.get("codec_type") == "video"
             and not s.get("disposition", {}).get("attached_pic"))
    num, den = (v.get("avg_frame_rate") or v.get("r_frame_rate") or "25/1").split("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 25.0
    nf = int(v["nb_frames"]) if str(v.get("nb_frames", "")).isdigit() else None
    a = audio_params(meta)
    return VideoInfo(int(v["width"]), int(v["height"]), fps, f"{num}/{den}", nf, a is not None, a,
                     v.get("codec_name", "h264"), int(v.get("bit_rate") or 0), meta)


def iter_frames(path, info: VideoInfo, chunk: int) -> Iterator[np.ndarray]:
    """Yield (n<=chunk, H, W, 3) uint8 arrays: one GOP at a time, constant memory."""
    cmd = [FFMPEG, "-v", "error", "-i", str(path), "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    fsize = info.width * info.height * 3
    try:
        while True:
            buf = p.stdout.read(fsize * chunk)
            if not buf:
                break
            n = len(buf) // fsize
            if n == 0:
                break
            yield np.frombuffer(buf[: n * fsize], dtype=np.uint8).reshape(n, info.height, info.width, 3)
    finally:
        p.stdout.close()
        p.wait()


def sample_frames(path, n: int = 24, max_side: int = 0) -> List[np.ndarray]:
    """Up to ``n`` evenly spaced frames (for detection)."""
    info = video_info(path)
    dur = float(info.meta.get("format", {}).get("duration") or 0) or (info.n_frames or 50) / info.fps
    rate = max(n / max(dur, 1e-3), 0.05)
    cmd = [FFMPEG, "-v", "error", "-i", str(path), "-map", "0:v:0", "-vf", f"fps={rate:.6f}",
           "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = run(cmd)
    fs = info.width * info.height * 3
    k = len(raw) // fs
    return [np.frombuffer(raw[i * fs:(i + 1) * fs], dtype=np.uint8).reshape(info.height, info.width, 3)
            for i in range(k)]


class VideoWriter:
    """Raw RGB frames in, H.264/H.265 out, with a fixed GOP so we know which frames are I-frames."""

    def __init__(self, path, info: VideoInfo, gop: int, crf: int = 18, preset: str = "medium",
                 codec: str = "libx264", audio_path: Optional[str] = None, maxrate: Optional[int] = None):
        cmd = [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{info.width}x{info.height}", "-r", info.fps_str, "-i", "-"]
        if audio_path:
            cmd += ["-i", str(audio_path)]
        cmd += ["-map", "0:v:0"] + (["-map", "1:a:0", "-c:a", "copy"] if audio_path else [])
        cmd += ["-c:v", codec, "-crf", str(crf), "-preset", preset, "-pix_fmt", "yuv420p",
                "-g", str(gop), "-keyint_min", str(gop)]
        if maxrate:   # constrained CRF: quality-driven, but never far above the source bitrate
            cmd += ["-maxrate", str(maxrate), "-bufsize", str(2 * maxrate)]
        if codec == "libx264":
            cmd += ["-sc_threshold", "0"]
        else:
            cmd += ["-x265-params", f"scenecut=0:keyint={gop}:min-keyint={gop}:log-level=error"]
        if str(path).lower().endswith((".mp4", ".mov", ".m4v")):
            cmd += ["-movflags", "+faststart"]
        cmd += [str(path)]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frames: np.ndarray) -> None:
        self.p.stdin.write(np.ascontiguousarray(frames, dtype=np.uint8).tobytes())

    def close(self) -> None:
        self.p.stdin.close()
        err = self.p.stderr.read().decode(errors="replace")
        self.p.stderr.close()
        if self.p.wait() != 0:
            raise RuntimeError(f"ffmpeg encode failed: {err[-800:]}")
