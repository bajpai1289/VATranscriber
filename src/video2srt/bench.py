"""Phase 1 model benchmark: WER, real-time factor, peak VRAM -- one subprocess per candidate.

Each candidate runs in a fresh process (clean VRAM peak, isolated crashes/OOMs) under the offline
env + netguard, so the benchmark doubles as a no-network check.

RTF = transcription seconds / audio seconds (model load and a 10 s warm-up are excluded and reported
separately). Whisper candidates run the production path: Silero VAD + batched inference.
"""
from __future__ import annotations

import inspect
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

DEFAULT_CANDIDATES = [  # name:device:compute:batch_size   (batch 0 = sequential, non-batched)
    "distil-large-v3:cuda:int8_float16:8",
    "distil-large-v3.5:cuda:int8_float16:8",
    "small.en:cuda:float16:8",
    "base.en:cpu:int8:0",
    "parakeet-tdt-0.6b-v2:cpu:int8:0",
]

# ------------------------------------------------------------------ WER
_NON_SPEECH = re.compile(r"\[[^\]]*\]|\([^)]*\)|[\u266a\u266b]+")


def normalize(text: str) -> list[str]:
    t = _NON_SPEECH.sub(" ", text.lower()).replace("\u2019", "'")
    t = re.sub(r"(?<=\w)-(?=\w)", " ", t)
    t = re.sub(r"[^a-z0-9' ]+", " ", t)
    t = re.sub(r"(?<![a-z0-9])'|'(?![a-z0-9])", " ", t)
    return t.split()


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def wer_percent(ref_text: str, hyp_text: str) -> tuple[float, int]:
    ref, hyp = normalize(ref_text), normalize(hyp_text)
    if not ref:
        raise ValueError("Reference transcript is empty after normalisation.")
    return 100.0 * edit_distance(ref, hyp) / len(ref), len(ref)


# ------------------------------------------------------------------ VRAM
class VramSampler:
    """Polls whole-device used VRAM via NVML. 'total' is what must fit in 4 GB (includes the desktop
    and the CUDA context); 'delta' is peak minus the baseline taken before the model loaded."""

    def __init__(self, index: int = 0, interval: float = 0.05):
        self.ok, self.error, self.interval = False, "", interval
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nv, self._h = pynvml, pynvml.nvmlDeviceGetHandleByIndex(index)
            self.device_total_mb = self._nv.nvmlDeviceGetMemoryInfo(self._h).total / 2**20
            self.ok = True
        except Exception as e:  # nvidia-ml-py missing / no NVML
            self.error = str(e)
        self.baseline_mb = self.peak_mb = 0.0
        self._stop = threading.Event()
        self._th: threading.Thread | None = None

    def _used(self) -> float:
        return self._nv.nvmlDeviceGetMemoryInfo(self._h).used / 2**20

    def start(self) -> None:
        if not self.ok:
            return
        self.baseline_mb = self.peak_mb = self._used()

        def loop():
            while not self._stop.is_set():
                self.peak_mb = max(self.peak_mb, self._used())
                time.sleep(self.interval)

        self._th = threading.Thread(target=loop, daemon=True)
        self._th.start()

    def stop(self) -> dict:
        if not self.ok:
            return {"peak_vram_total_mb": None, "peak_vram_delta_mb": None, "vram_note": self.error}
        self._stop.set()
        if self._th:
            self._th.join()
        self.peak_mb = max(self.peak_mb, self._used())
        return {"peak_vram_total_mb": round(self.peak_mb), "peak_vram_delta_mb": round(self.peak_mb - self.baseline_mb),
                "device_vram_mb": round(self.device_total_mb)}


# ------------------------------------------------------------------ worker (runs inside the subprocess)
def _filter_kwargs(fn, kw: dict) -> tuple[dict, list[str]]:
    params = inspect.signature(fn).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kw, []
    return {k: v for k, v in kw.items() if k in params}, [k for k in kw if k not in params]


def _max_repeat(texts: list[str]) -> int:
    best = run = 1 if texts else 0
    for a, b in zip(texts, texts[1:]):
        run = run + 1 if a.strip().lower() == b.strip().lower() else 1
        best = max(best, run)
    return best


def _infer_whisper(mdir, device, compute, batch, beam, audio):
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    t0 = time.perf_counter()
    model = WhisperModel(str(mdir), device=device, compute_type=compute, local_files_only=True)
    t_load = time.perf_counter() - t0
    fn = BatchedInferencePipeline(model=model).transcribe if batch > 0 else model.transcribe
    kw = dict(language="en", beam_size=beam, vad_filter=True,
              compression_ratio_threshold=2.4, log_prob_threshold=-1.0, no_speech_threshold=0.6,
              condition_on_previous_text=False,
              # Batched mode defaults to without_timestamps=True (one coarse segment per VAD chunk);
              # subtitles need real segment timestamps, so force them on.
              without_timestamps=False)
    if batch > 0:
        kw["batch_size"] = batch
    kw, dropped = _filter_kwargs(fn, kw)

    def run(a):
        segs, _ = fn(a, **kw)
        return [(s.start, s.end, s.text) for s in segs]

    run(audio[: 16000 * 10])  # warm-up (kernel init, cudnn autotune) -- excluded from timing
    t1 = time.perf_counter()
    out = run(audio)
    return out, t_load, time.perf_counter() - t1, {"dropped_kwargs": dropped}


def _infer_sherpa(mdir, audio):
    import sherpa_onnx

    t0 = time.perf_counter()
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(mdir / "encoder.int8.onnx"), decoder=str(mdir / "decoder.int8.onnx"),
        joiner=str(mdir / "joiner.int8.onnx"), tokens=str(mdir / "tokens.txt"),
        model_type="nemo_transducer", num_threads=min(8, os.cpu_count() or 4), decoding_method="greedy_search")
    t_load = time.perf_counter() - t0

    def run(a):
        s = rec.create_stream()
        s.accept_waveform(16000, a)
        rec.decode_stream(s)
        return s.result.text

    run(audio[: 16000 * 10])
    t1 = time.perf_counter()
    text = run(audio)
    return [(0.0, len(audio) / 16000, text)], t_load, time.perf_counter() - t1, {}


def worker_main(p: dict) -> None:
    from . import cuda_libs, netguard
    from .audio import load_float32
    from .config import apply_offline_env
    from .models import REGISTRY

    apply_offline_env()
    netguard.install()
    cuda_libs.setup()
    spec, device = REGISTRY[p["name"]], p["device"]
    res: dict = {"candidate": p["label"], "status": "ok"}
    sampler = VramSampler() if device == "cuda" else None
    try:
        audio, dur = load_float32(p["audio"], p["workdir"])
        res["audio_seconds"] = round(dur, 1)
        if sampler:
            sampler.start()
        mdir = Path(p["models_dir"]) / p["name"]
        if spec.engine == "sherpa-transducer":
            segs, t_load, t_inf, extra = _infer_sherpa(mdir, audio)
        else:
            segs, t_load, t_inf, extra = _infer_whisper(mdir, device, p["compute"], p["batch"], p["beam"], audio)
        texts = [s[2] for s in segs]
        hyp = " ".join(t.strip() for t in texts)
        hyp_dir = Path(p["workdir"]) / "bench_hyp"
        hyp_dir.mkdir(parents=True, exist_ok=True)
        hyp_file = hyp_dir / (re.sub(r"[^A-Za-z0-9.]+", "_", p["label"]) + ".txt")
        hyp_file.write_text(hyp, encoding="utf-8")
        res.update(rtf=round(t_inf / dur, 4), load_s=round(t_load, 1), infer_s=round(t_inf, 1),
                   segments=len(segs), max_repeat=_max_repeat(texts), hyp_file=str(hyp_file), **extra)
        if p.get("reference"):
            w, n_ref = wer_percent(Path(p["reference"]).read_text(encoding="utf-8"), hyp)
            res.update(wer=round(w, 2), ref_words=n_ref)
    except netguard.NetworkAccessAttempted as e:
        res.update(status="NETWORK_ATTEMPT", error=str(e))
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        res.update(status="oom" if "out of memory" in msg.lower() else "error", error=msg[:500])
    if sampler:
        res.update(sampler.stop())
    res["network_attempts"] = len(netguard.attempts())
    print("RESULT:" + json.dumps(res), flush=True)


# ------------------------------------------------------------------ orchestrator
def _parse(c: str) -> dict:
    parts = c.split(":")
    if len(parts) != 4 or parts[1] not in ("cpu", "cuda"):
        raise SystemExit(f"Bad candidate '{c}'. Use name:device:compute:batch, e.g. distil-large-v3:cuda:int8_float16:8")
    return {"name": parts[0], "device": parts[1], "compute": parts[2], "batch": int(parts[3]), "label": c}


def pick_default(rows: list[dict], vram_budget_mb: float) -> dict | None:
    ok = [r for r in rows if r["status"] == "ok" and r.get("wer") is not None
          and (r.get("peak_vram_total_mb") is None or r["peak_vram_total_mb"] <= vram_budget_mb)]
    if not ok:
        return None
    best = min(r["wer"] for r in ok)
    return min((r for r in ok if r["wer"] <= best + 1.0), key=lambda r: r["rtf"])


def run_bench(audio: str, reference: str | None, candidates: list[str] | None, models_dir: str | None,
              workdir: str | None, beam: int, out: str, timeout: int, vram_budget_mb: float) -> int:
    from .audio import extract_audio
    from .config import models_root, work_root
    from .models import REGISTRY

    mroot, wroot = models_root(models_dir), work_root(workdir)
    dur = extract_audio(audio, wroot).duration
    ref_words = len(normalize(Path(reference).read_text(encoding="utf-8"))) if reference else 0
    print(f"Sample: {audio}  ({dur:.0f} s)   reference: "
          + (f"{ref_words} words" if reference else "none (DRAFT MODE: no WER, hypothesis texts are saved)")
          + f"   beam={beam}")
    if dur > 600:
        print("  note: > 10 min; Parakeet decodes the whole clip in one pass and may be slow/heavy.")
    if reference and ref_words < 1000:
        print("  note: < 1000 reference words: WER differences under ~1-2 points are noise. Use a longer sample if you can.")

    rows = []
    for c in candidates or DEFAULT_CANDIDATES:
        cand = _parse(c)
        spec = REGISTRY.get(cand["name"])
        if spec is None:
            rows.append({"candidate": c, "status": "unknown model"})
            continue
        if not all((mroot / cand["name"] / f).is_file() for f in spec.required_files):
            rows.append({"candidate": c, "status": "not downloaded"})
            print(f"  - {c}: skipped (model not downloaded)")
            continue
        print(f"  - running {c} ...", flush=True)
        payload = {**cand, "audio": str(audio), "reference": str(reference) if reference else None, "models_dir": str(mroot),
                   "workdir": str(wroot), "beam": beam}
        try:
            r = subprocess.run([sys.executable, "-m", "video2srt.bench", "worker", json.dumps(payload)],
                               capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            rows.append({"candidate": c, "status": "timeout"})
            continue
        line = next((l for l in reversed(r.stdout.splitlines()) if l.startswith("RESULT:")), None)
        if line:
            rows.append(json.loads(line[7:]))
        else:
            rows.append({"candidate": c, "status": f"crash(exit {r.returncode})",
                         "error": (r.stderr.strip().splitlines() or [""])[-1][:300]})
    # ---- table
    hdr = f"{'candidate':42} {'status':10} {'WER%':>6} {'RTF':>7} {'load s':>7} {'VRAM peak/delta MB':>19} {'segs':>5} {'rep':>3}"
    print("\n" + hdr + "\n" + "-" * len(hdr))
    for r in rows:
        v = (f"{r['peak_vram_total_mb']}/{r['peak_vram_delta_mb']}" if r.get("peak_vram_total_mb") is not None else "-")
        print(f"{r['candidate']:42} {r['status']:10} {r.get('wer', '-'):>6} {r.get('rtf', '-'):>7} "
              f"{r.get('load_s', '-'):>7} {v:>19} {r.get('segments', '-'):>5} {r.get('max_repeat', '-'):>3}")
        if r.get("error"):
            print(f"      ! {r['error']}")
    bad = [r for r in rows if r.get("network_attempts") or r["status"] == "NETWORK_ATTEMPT"]
    if bad:
        print("\n!! NETWORK ACCESS WAS ATTEMPTED by:", ", ".join(r["candidate"] for r in bad))
    for r in rows:
        if r.get("hyp_file"):
            print(f"  text: {r['hyp_file']}")
    pick = pick_default(rows, vram_budget_mb)
    print("\nSelection rule: lowest WER among runs that finished and peaked <= "
          f"{vram_budget_mb:.0f} MB VRAM; any run within 1.0 WER point of the best competes on RTF.")
    print("Default pick:", pick["candidate"] if pick else
          ("n/a in draft mode - supply --reference" if not reference else "none (no candidate completed)"))
    if pick and REGISTRY[pick["candidate"].split(":")[0]].segment_timestamps is False:
        print("  caution: this backend has no native segment timestamps; the backend layer would need extra work.")
    print("RTF < 1 is faster than real time. 'rep' = longest run of identical consecutive segments (>2 suggests a loop).")
    Path(out).write_text(json.dumps({"audio": str(audio), "audio_seconds": dur, "ref_words": ref_words, "rows": rows,
                                     "pick": pick["candidate"] if pick else None}, indent=2))
    print(f"Saved {out}")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "worker":
        worker_main(json.loads(sys.argv[2]))
