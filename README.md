# video2srt  (phases 1-2: setup, doctor, benchmark, audio extraction)

Offline video -> segment-level SRT. English only, no diarization. Nothing is built yet beyond phases 1-2.

## Layout
```
pyproject.toml                  pinned deps; extras: [cuda], [bench-extra]
tools/download_models.py        the ONLY online script (fetch + MANIFEST.json with SHA-256)
models/<name>/                  local model dirs (gitignored)
work/<key>/audio.s16le          extracted PCM cache (gitignored)
src/video2srt/
  cli.py        doctor | bench | selftest | extract | sample
  config.py     offline env vars, paths          models.py   registry + device resolution
  cuda_libs.py  loads pip cuBLAS/cuDNN (Linux+Windows) netguard.py  socket guard (fail loudly)
  doctor.py     environment checks + smoke tests   audio.py     ffprobe/ffmpeg extraction + mmap reader
  bench.py      WER / RTF / peak-VRAM benchmark    selftest.py  offline proof
  (later) vad.py chunker.py backends/ segmenter.py srt.py pipeline.py web/
```

## Pinned versions (verified 2026-12-04)
faster-whisper 1.2.1 (latest, MIT) - ctranslate2 4.8.3 (latest; CUDA 12 + cuDNN 9 only) - nvidia-cublas-cu12 12.8.4.1.
Unverified, therefore bounded rather than pinned: nvidia-cudnn-cu12 (>=9.1,<10), nvidia-ml-py, sherpa-onnx.
Freeze a lock once `doctor` passes:  `pip freeze > requirements.lock`.
Do NOT install `faster-whisper2` / `ctranslate2-rapid-whisper`: look-alike third-party packages, not SYSTRAN's.

## Setup
Windows (PowerShell):
```
winget install Gyan.FFmpeg
py -3.12 -m venv .venv ; .\.venv\Scripts\Activate.ps1
python -m pip install -U pip ; pip install -e ".[cuda]"
```
Linux:
```
sudo apt install ffmpeg
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -U pip && pip install -e ".[cuda]"
```
Optional, only to benchmark Parakeet: `pip install -e ".[bench-extra]"`.

Download models (online, once; afterwards everything is offline):
```
python tools/download_models.py distil-large-v3 distil-large-v3.5 small.en base.en parakeet-tdt-0.6b-v2
```

## Validate
```
video2srt doctor                      # exit 0 = CPU path ready; add --strict-gpu to require GPU
video2srt selftest --device auto      # offline proof -> netproof.json
unshare -rn python -m video2srt selftest   # Linux hard proof (no network namespace)
video2srt extract in.mp4              # extraction, cache, timing
video2srt sample in.mp4 --start 600 --duration 240 -o sample.wav
video2srt bench --audio sample.wav    # DRAFT mode: no WER, saves each model's text to work/bench_hyp/
# correct one draft against the audio by ear -> reference.txt (digits/spelling in the style you want)
video2srt bench --audio sample.wav --reference reference.txt
```
Pick a sample with real dialogue, music and background noise; 4+ minutes (1000+ words) for meaningful WER.
