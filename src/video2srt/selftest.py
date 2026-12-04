"""`video2srt selftest`: prove a full local run (ffmpeg -> extract -> model load -> transcribe) makes no
network access. Runs under HF_HUB_OFFLINE=1 and a socket guard, with a positive control showing the
guard really blocks connections."""
from __future__ import annotations

import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import cuda_libs, netguard
from .audio import MediaError, extract_audio, require_binary
from .config import apply_offline_env, models_root, work_root
from .models import REGISTRY, resolve_device


def _make_test_video(path: Path) -> None:
    cmd = [require_binary("ffmpeg"), "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
           "-f", "lavfi", "-i", "sine=frequency=300:duration=4",
           "-f", "lavfi", "-i", "color=c=black:s=128x72:d=4:r=10",
           "-shortest", "-c:v", "mpeg4", "-c:a", "aac", str(path)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise MediaError(f"could not synthesize test video: {r.stderr.strip()[:300]}")


def run(models_dir: str | None, model: str | None, device: str, proof: str) -> int:
    apply_offline_env()
    cuda_libs.setup()
    patched = netguard.install()
    steps: list[tuple[str, bool, str]] = []

    # 1. positive control: the guard must actually block a connection
    try:
        socket.create_connection(("example.com", 80), timeout=1)
        steps.append(("guard positive control", False, "connection was NOT blocked - guard is broken"))
    except netguard.NetworkAccessAttempted:
        steps.append(("guard positive control", True, "outbound connect to example.com:80 was blocked"))
    control_hits = len(netguard.attempts())
    netguard.clear_attempts()

    root, work = models_root(models_dir), Path(tempfile.mkdtemp(prefix="v2s_selftest_"))
    # 2. ffmpeg + extraction on a synthetic video (no user data needed)
    try:
        vid = work / "synthetic.mp4"
        _make_test_video(vid)
        res = extract_audio(vid, work_root(None) / "_selftest", force=True)
        ok = abs(res.duration - 4.0) < 0.5
        steps.append(("ffmpeg extraction", ok, f"{res.duration:.2f} s of 16 kHz mono PCM (expected ~4.0)"))
    except Exception as e:
        steps.append(("ffmpeg extraction", False, f"{type(e).__name__}: {e}"))
        res = None

    # 3. model load (local path only) + transcribe
    name = model or next((n for n in ("base.en", "small.en", "distil-large-v3")
                          if all((root / n / f).is_file() for f in REGISTRY[n].required_files)), None)
    model_ran = False
    if res is None:
        steps.append(("model load + transcribe", False, "skipped (extraction failed)"))
    elif name is None:
        steps.append(("model load + transcribe", False, f"no model found in {root} - run tools/download_models.py first"))
    else:
        dev = resolve_device(device)
        spec = REGISTRY[name]
        compute = (spec.gpu_compute if dev == "cuda" else spec.cpu_compute) or "int8"
        try:
            from faster_whisper import WhisperModel

            from .audio import AudioStore

            t0 = time.perf_counter()
            m = WhisperModel(str(root / name), device=dev, compute_type=compute, local_files_only=True)
            segs, _ = m.transcribe(AudioStore(res.pcm_path).read(0, 4), language="en", beam_size=1, vad_filter=False)
            list(segs)
            model_ran = True
            steps.append(("model load + transcribe", True, f"{name} on {dev}/{compute} in {time.perf_counter() - t0:.1f} s, local path only"))
        except netguard.NetworkAccessAttempted as e:
            steps.append(("model load + transcribe", False, str(e)))
        except Exception as e:
            steps.append(("model load + transcribe", False, f"{type(e).__name__}: {e}"))

    hits = netguard.attempts()
    steps.append(("no network attempts during run", not hits, "0 attempts" if not hits else f"{len(hits)} attempt(s): {hits[:3]}"))

    print("video2srt selftest  (HF_HUB_OFFLINE=1, socket guard on)\n")
    for n, ok, d in steps:
        print(f"[{' OK ' if ok else 'FAIL'}] {n}: {d}")
    all_ok = all(ok for _, ok, _ in steps)
    p = netguard.write_proof(proof, python=sys.executable, patched=patched, control_blocked_attempts=control_hits,
                             model=name, model_ran=model_ran, verdict="PASS" if all_ok else "FAIL",
                             steps=[{"step": n, "ok": ok, "detail": d} for n, ok, d in steps])
    print(f"\nProof written to {p}")
    print("\nThe guard sees Python-level sockets only. For hard, OS-level proof run the same command with the "
          "network cut:")
    if sys.platform == "win32":
        print('  PowerShell (admin):  New-NetFirewallRule -DisplayName "v2s-block" -Direction Outbound '
              f'-Program "{sys.executable}" -Action Block')
        print("                       video2srt selftest    # then: Remove-NetFirewallRule -DisplayName v2s-block")
    else:
        print("  Linux:  unshare -rn python -m video2srt selftest     # new empty network namespace, no interfaces")
    return 0 if all_ok else 1
