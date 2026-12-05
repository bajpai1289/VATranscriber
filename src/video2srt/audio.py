"""Phase 2: ffmpeg audio extraction (16 kHz mono s16le) + constant-memory access.

ffmpeg decodes the audio stream straight to a raw PCM file on disk (video is never decoded,
nothing is held in Python memory). AudioStore then memory-maps that file, so later phases can
read any [start, end) window without loading the whole track. PCM time 0 == container time 0.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .config import UserError

SAMPLE_RATE = 16_000
_BYTES = 2  # s16le


class MediaError(UserError):
    pass


def require_binary(name: str) -> str:
    p = shutil.which(name)
    if not p:
        raise MediaError(
            f"'{name}' not found on PATH. Install ffmpeg "
            "(Linux: sudo apt install ffmpeg | Windows: winget install Gyan.FFmpeg) and reopen the terminal."
        )
    return p


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


@dataclass
class MediaInfo:
    path: Path
    duration: float
    audio_streams: list[dict]


def probe(path: str | os.PathLike) -> MediaInfo:
    path = Path(path)
    if not path.is_file():
        raise MediaError(f"File not found: {path}")
    r = subprocess.run(
        [require_binary("ffprobe"), "-v", "error", "-print_format", "json",
         "-show_format", "-show_streams", str(path)],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise MediaError(f"ffprobe could not read {path.name}: {r.stderr.strip()[:400]}")
    data = json.loads(r.stdout or "{}")
    audio = []
    for s in data.get("streams", []):
        if s.get("codec_type") == "audio":
            tags = s.get("tags") or {}
            audio.append({
                "audio_index": len(audio), "codec": s.get("codec_name"),
                "channels": s.get("channels"), "sample_rate": s.get("sample_rate"),
                "language": tags.get("language"), "title": tags.get("title"),
            })
    dur = _f((data.get("format") or {}).get("duration"))
    if dur <= 0:
        dur = max((_f(s.get("duration")) for s in data.get("streams", [])), default=0.0)
    return MediaInfo(path, dur, audio)


@dataclass
class ExtractResult:
    pcm_path: Path
    n_samples: int
    cached: bool
    elapsed: float
    info: MediaInfo
    audio_index: int

    @property
    def duration(self) -> float:
        return self.n_samples / SAMPLE_RATE


def _cache_key(path: Path, audio_index: int) -> str:
    st = path.stat()
    raw = f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{audio_index}|{SAMPLE_RATE}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def extract_audio(
    video: str | os.PathLike,
    workdir: str | os.PathLike,
    audio_index: int = 0,
    *,
    force: bool = False,
    progress: Callable[[float, float], None] | None = None,
) -> ExtractResult:
    """Extract one audio stream to <workdir>/<key>/audio.s16le. Cached by path+size+mtime+stream."""
    video = Path(video)
    info = probe(video)
    if not info.audio_streams:
        raise MediaError(f"{video.name} has no audio stream.")
    if not 0 <= audio_index < len(info.audio_streams):
        raise MediaError(f"audio stream {audio_index} not found; available: {info.audio_streams}")

    d = Path(workdir) / _cache_key(video, audio_index)
    d.mkdir(parents=True, exist_ok=True)
    pcm, meta, part = d / "audio.s16le", d / "audio.json", d / "audio.s16le.part"

    if not force and pcm.exists() and meta.exists():
        try:
            m = json.loads(meta.read_text())
            if m.get("complete") and pcm.stat().st_size == m["n_samples"] * _BYTES:
                return ExtractResult(pcm, m["n_samples"], True, 0.0, info, audio_index)
        except (ValueError, KeyError, OSError):
            pass  # fall through and re-extract

    cmd = [
        require_binary("ffmpeg"), "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(video), "-map", f"0:a:{audio_index}", "-vn", "-sn", "-dn",
        # pad/trim so PCM t=0 matches container t=0 even when the audio track starts late
        "-af", "aresample=async=1:first_pts=0",
        "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le",
        "-progress", "pipe:1", "-nostats", str(part),
    ]
    t0 = time.perf_counter()
    errors: list[str] = []
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.strip()
            key, _, val = line.partition("=")
            if key in ("out_time_us", "out_time_ms"):  # both are microseconds in practice
                if progress and val.lstrip("-").isdigit():
                    progress(max(0.0, int(val) / 1e6), info.duration)
            elif key in ("progress", "bitrate", "total_size", "out_time", "speed", "fps", "stream_0_0_q") \
                    or key.startswith(("frame", "dup_", "drop_")):
                continue
            elif line:
                errors.append(line)
        rc = proc.wait()
    except BaseException:
        proc.kill()
        proc.wait()
        part.unlink(missing_ok=True)
        raise
    if rc != 0:
        part.unlink(missing_ok=True)
        raise MediaError(f"ffmpeg failed (exit {rc}): {' | '.join(errors[-5:])}")

    size = part.stat().st_size
    if size < _BYTES * SAMPLE_RATE // 10:
        part.unlink(missing_ok=True)
        raise MediaError("Extracted audio is empty/near-empty (silent or unreadable track?).")
    if size % _BYTES:
        with open(part, "r+b") as fh:
            fh.truncate(size - size % _BYTES)
        size -= size % _BYTES
    os.replace(part, pcm)
    n = size // _BYTES
    meta.write_text(json.dumps({
        "complete": True, "n_samples": n, "sample_rate": SAMPLE_RATE, "src": str(video.resolve()),
        "audio_index": audio_index, "probe_duration": info.duration,
    }, indent=2))
    if progress:
        progress(info.duration, info.duration)
    return ExtractResult(pcm, n, False, time.perf_counter() - t0, info, audio_index)


class AudioStore:
    """Read-only, memory-mapped view of the extracted PCM. Reads cost only the window requested."""

    def __init__(self, pcm_path: str | os.PathLike):
        self.path = Path(pcm_path)
        self.n_samples = self.path.stat().st_size // _BYTES
        self._mm = (np.memmap(self.path, dtype="<i2", mode="r", shape=(self.n_samples,))
                    if self.n_samples else np.zeros(0, dtype="<i2"))

    @property
    def duration(self) -> float:
        return self.n_samples / SAMPLE_RATE

    def read(self, start_s: float, end_s: float) -> np.ndarray:
        a = max(0, int(round(start_s * SAMPLE_RATE)))
        b = min(self.n_samples, int(round(end_s * SAMPLE_RATE)))
        if b <= a:
            return np.zeros(0, dtype=np.float32)
        return self._mm[a:b].astype(np.float32) / 32768.0


def load_float32(media: str | os.PathLike, workdir: str | os.PathLike) -> tuple[np.ndarray, float]:
    """Whole clip as float32 16 kHz mono. For SHORT clips only (benchmark / selftest)."""
    res = extract_audio(media, workdir)
    store = AudioStore(res.pcm_path)
    return store.read(0, store.duration), store.duration


def cut_sample(src: str | os.PathLike, dst: str | os.PathLike, start: float, duration: float,
               audio_index: int = 0) -> Path:
    """Cut a short 16 kHz mono WAV clip (for benchmarking) without decoding the whole file."""
    dst = Path(dst)
    cmd = [require_binary("ffmpeg"), "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
           "-ss", str(start), "-t", str(duration), "-i", str(src), "-map", f"0:a:{audio_index}",
           "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(dst)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not dst.exists():
        raise MediaError(f"ffmpeg sample cut failed: {r.stderr.strip()[:400]}")
    return dst
