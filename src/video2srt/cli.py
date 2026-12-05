"""video2srt command line. Phases 1-2: doctor, bench, selftest, extract, sample.
The final `video2srt in.mp4 -o out.srt` entry point arrives with the pipeline phases."""
from __future__ import annotations

import argparse
import sys

from .config import UserError


SUBCOMMANDS = {"convert", "doctor", "bench", "selftest", "extract", "sample"}


def _extract(a) -> int:
    from .audio import extract_audio
    from .config import work_root
    from .pipeline import extraction_progress

    cb, close = extraction_progress()
    res = extract_audio(a.video, work_root(a.workdir), a.audio_stream, force=a.force, progress=cb)
    close()
    mb = res.pcm_path.stat().st_size / 2**20
    print(f"audio : {res.pcm_path}  ({mb:.0f} MiB, {res.duration:.1f} s, 16 kHz mono s16le)")
    print(f"source: {res.info.duration:.1f} s container duration; {len(res.info.audio_streams)} audio stream(s); "
          f"used #{res.audio_index}")
    print("cache : hit (no work done)" if res.cached else f"took  : {res.elapsed:.1f} s ({res.duration / max(res.elapsed, 1e-9):.0f}x real time)")
    if abs(res.duration - res.info.duration) > 1.0:
        print(f"WARNING: PCM length differs from container duration by {abs(res.duration - res.info.duration):.1f} s")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] not in SUBCOMMANDS and not argv[0].startswith("-"):
        argv = ["convert"] + argv          # `video2srt in.mp4 -o out.srt` is shorthand for `convert`

    p = argparse.ArgumentParser(prog="video2srt", description="Offline video -> SRT subtitles.")
    sub = p.add_subparsers(dest="cmd")

    v = sub.add_parser("convert", help="video -> .srt (this is the main command)")
    v.add_argument("video")
    v.add_argument("-o", "--output", help="output .srt (default: next to the video)")
    v.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    v.add_argument("--model", default="small.en")
    v.add_argument("--models-dir")
    v.add_argument("--workdir")
    v.add_argument("--audio-stream", type=int, default=0, help="which audio track (0 = first)")
    v.add_argument("--block-seconds", type=float, default=300.0)
    v.add_argument("--net-guard", action="store_true", help="make any network attempt a loud error")
    v.add_argument("--force", action="store_true", help="ignore saved progress and redo everything")

    d = sub.add_parser("doctor", help="check driver, CUDA libs, CTranslate2, ffmpeg, models")
    d.add_argument("--models-dir")
    d.add_argument("--hashes", action="store_true", help="verify SHA-256 of model files (slower)")
    d.add_argument("--no-smoke", action="store_true", help="skip the load+run smoke tests")
    d.add_argument("--strict-gpu", action="store_true", help="exit 1 if the GPU path is not ready")

    b = sub.add_parser("bench", help="benchmark ASR candidates: WER / RTF / peak VRAM")
    b.add_argument("--audio", required=True, help="short clip (any audio/video file; see `sample`)")
    b.add_argument("--reference", help="UTF-8 text file with the correct transcript (omit = draft mode: no WER, "
                                       "saves each model's text so you can correct one into a reference)")
    b.add_argument("--candidates", help="comma list name:device:compute:batch (default: built-in set)")
    b.add_argument("--models-dir")
    b.add_argument("--workdir")
    b.add_argument("--beam-size", type=int, default=5)
    b.add_argument("--out", default="bench_results.json")
    b.add_argument("--timeout", type=int, default=1800, help="per-candidate seconds")
    b.add_argument("--vram-budget-mb", type=float, default=3600)

    s = sub.add_parser("selftest", help="prove a local run makes no network access")
    s.add_argument("--models-dir")
    s.add_argument("--model")
    s.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda"])
    s.add_argument("--proof", default="netproof.json")

    e = sub.add_parser("extract", help="extract 16 kHz mono audio from a video (cached)")
    e.add_argument("video")
    e.add_argument("--audio-stream", type=int, default=0)
    e.add_argument("--workdir")
    e.add_argument("--force", action="store_true")

    c = sub.add_parser("sample", help="cut a short WAV clip for benchmarking")
    c.add_argument("video")
    c.add_argument("-o", "--out", default="sample.wav")
    c.add_argument("--start", type=float, default=0.0, help="seconds")
    c.add_argument("--duration", type=float, default=180.0, help="seconds")
    c.add_argument("--audio-stream", type=int, default=0)

    a = p.parse_args(argv)
    try:
        if a.cmd == "convert":
            from pathlib import Path

            from .pipeline import convert
            out = a.output or str(Path(a.video).with_suffix(".srt"))
            convert(a.video, out, model=a.model, device=a.device, models_dir=a.models_dir, workdir=a.workdir,
                    audio_stream=a.audio_stream, block_seconds=max(a.block_seconds, 60.0), force=a.force,
                    net_guard=a.net_guard)
            return 0
        if a.cmd == "doctor":
            from .doctor import run
            return run(a.models_dir, a.hashes, not a.no_smoke, a.strict_gpu)
        if a.cmd == "bench":
            from .bench import run_bench
            cands = [x for x in a.candidates.split(",") if x] if a.candidates else None
            return run_bench(a.audio, a.reference, cands, a.models_dir, a.workdir, a.beam_size, a.out, a.timeout,
                             a.vram_budget_mb)
        if a.cmd == "selftest":
            from .selftest import run
            return run(a.models_dir, a.model, a.device, a.proof)
        if a.cmd == "extract":
            return _extract(a)
        if a.cmd == "sample":
            from .audio import cut_sample
            out = cut_sample(a.video, a.out, a.start, a.duration, a.audio_stream)
            print(f"wrote {out}")
            return 0
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except UserError as ex:  # missing model, bad file, ...: readable message, no traceback
        print(f"error: {ex}", file=sys.stderr)
        return 2
    p.print_help()
    print("\n(Subtitle generation: `video2srt in.mp4 -o out.srt` lands in a later phase.)")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
