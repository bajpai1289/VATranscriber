"""The whole job, start to finish.

    video --ffmpeg--> audio file --> blocks (~5 min) --> Whisper --> cues --> .srt

After every block the result is saved to disk ("checkpoint"). If the program stops half way,
running the same command again skips the blocks that are already done.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from . import netguard
from .audio import AudioStore, extract_audio
from .blocks import plan_blocks
from .config import apply_offline_env, work_root
from .segmenter import Seg, build_cues
from .srt import write_srt
from .transcribe import WhisperBackend


def extraction_progress():
    """Returns (callback, close). The callback draws/updates a progress bar while ffmpeg runs."""
    from tqdm import tqdm

    state = {"bar": None}

    def callback(done: float, total: float) -> None:
        if state["bar"] is None:
            state["bar"] = tqdm(total=round(total, 1), unit="s", desc="extract audio")
        state["bar"].n = round(min(done, total), 1)
        state["bar"].refresh()

    def close() -> None:
        if state["bar"]:
            state["bar"].close()

    return callback, close


def _save_json_atomically(path: Path, data: dict) -> None:
    """Write to a temporary file, then rename. A crash mid-write can never leave a half-written
    checkpoint behind, because the rename is all-or-nothing."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, path)


def convert(video, out_srt, *, model="small.en", device="auto", models_dir=None, workdir=None,
            audio_stream=0, block_seconds=300.0, force=False, net_guard=False, backend=None) -> int:
    """Returns the number of subtitles written. `backend` can be passed in for testing."""
    started = time.perf_counter()
    apply_offline_env()                         # tell Hugging Face libraries: never go online
    if net_guard:
        netguard.install()                      # and make any network attempt a loud error

    # ---- 1. audio ---------------------------------------------------------------------------
    print("[1/4] Extracting audio with ffmpeg")
    progress, close = extraction_progress()
    audio = extract_audio(video, work_root(workdir), audio_stream, progress=progress)
    close()
    store = AudioStore(audio.pcm_path)
    print(f"      {store.duration / 60:.1f} min of audio" + (" (reused from cache)" if audio.cached else ""))

    # ---- 2. blocks --------------------------------------------------------------------------
    blocks = plan_blocks(store, target=block_seconds)
    print(f"[2/4] Planned {len(blocks)} block(s), cut at quiet moments")

    # Checkpoints live next to the audio cache. The folder name includes a fingerprint of the
    # settings, so changing the model or block size never reuses results made with other settings.
    fingerprint = hashlib.sha1(json.dumps([model, [(round(a, 2), round(b, 2)) for a, b in blocks], 1]).encode())
    ckpt_dir = audio.pcm_path.parent / f"asr-{fingerprint.hexdigest()[:8]}"
    ckpt_dir.mkdir(exist_ok=True)

    # ---- 3. speech recognition, block by block ----------------------------------------------
    pending = force or not all((ckpt_dir / f"block_{i:04d}.json").exists() for i in range(len(blocks)))
    if pending and backend is None:
        print(f"[3/4] Loading model '{model}'")
        backend = WhisperBackend(model, device, models_dir)
        print(f"      running on {backend.device}")
    print("[3/4] Transcribing")

    from tqdm import tqdm

    segments: list[Seg] = []
    bar = tqdm(total=round(store.duration), unit="s", desc="transcribe")
    for i, (start, end) in enumerate(blocks):
        ckpt = ckpt_dir / f"block_{i:04d}.json"
        if ckpt.exists() and not force:
            raw = json.loads(ckpt.read_text(encoding="utf-8"))["segments"]       # already done earlier
        else:
            found = backend.transcribe(store.read(start, end))
            # Whisper's times count from the start of the block we gave it; add the block's
            # position in the video so they become times in the whole video.
            raw = [[s.start + start, s.end + start, s.text] for s in found]
            _save_json_atomically(ckpt, {"start": start, "end": end, "segments": raw})
        segments.extend(Seg(*r) for r in raw)
        bar.update(round(end - start))
    bar.close()

    # ---- 4. subtitles -----------------------------------------------------------------------
    print("[4/4] Building subtitles")
    cues = build_cues(segments)
    write_srt(cues, out_srt)

    elapsed = time.perf_counter() - started
    print(f"Done: {len(cues)} subtitles -> {out_srt}   ({elapsed:.0f} s total)")
    if net_guard:
        hits = netguard.attempts()
        print("Network guard: " + ("0 attempts (clean)" if not hits else f"!! {len(hits)} attempt(s): {hits[:3]}"))
    return len(cues)
