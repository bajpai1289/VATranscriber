"""video2srt command line. Phases 1-2: doctor, bench, selftest, extract, sample.
The final `video2srt in.mp4 -o out.srt` entry point arrives with the pipeline phases."""
from __future__ import annotations

import argparse
import sys


def _extract(a) -> int:
    from tqdm import tqdm

    from .audio import extract_audio
    from .config import work_root

    bar = None

    def cb(done: float, total: float) -> None:
        nonlocal bar
        if bar is None:
            bar = tqdm(total=round(total, 1), unit="s", desc="extract audio")
        bar.n = round(min(done, total), 1)
        bar.refresh()

    res = extract_audio(a.video, work_root(a.workdir), a.audio_stream, force=a.force, progress=cb)
    if bar:
        bar.close()
    mb = res.pcm_path.stat().st_size / 2**20
    print(f"audio : {res.pcm_path}  ({mb:.0f} MiB, {res.duration:.1f} s, 16 kHz mono s16le)")
    print(f"source: {res.info.duration:.1f} s container duration; {len(res.info.audio_streams)} audio stream(s); "
          f"used #{res.audio_index}")
    print("cache : hit (no work done)" if res.cached else f"took  : {res.elapsed:.1f} s ({res.duration / max(res.elapsed, 1e-9):.0f}x real time)")
    if abs(res.duration - res.info.duration) > 1.0:
        print(f"WARNING: PCM length differs from container duration by {abs(res.duration - res.info.duration):.1f} s")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="video2srt", description="Offline video -> SRT subtitles (phases 1-2 commands).")
    sub = p.add_subparsers(dest="cmd")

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
    except Exception as ex:  # MediaError etc.: readable message, no traceback
        if type(ex).__name__ == "MediaError":
            print(f"error: {ex}", file=sys.stderr)
            return 2
        raise
    p.print_help()
    print("\n(Subtitle generation: `video2srt in.mp4 -o out.srt` lands in a later phase.)")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
