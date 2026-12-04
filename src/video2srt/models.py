"""Model registry. Models are loaded from LOCAL directories only (models/<name>/)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    engine: str                       # "ct2-whisper" | "sherpa-transducer"
    repo: str                         # Hugging Face repo (used only by tools/download_models.py)
    license: str
    required_files: tuple[str, ...]
    allow_patterns: tuple[str, ...]
    gpu_compute: str | None
    cpu_compute: str | None
    segment_timestamps: bool = True   # False: needs extra work to get segment-level times
    notes: str = ""


_CT2 = ("model.bin", "config.json", "tokenizer.json")
# 128-mel models need preprocessor_config.json, otherwise faster-whisper silently assumes 80 mels.
_CT2_128 = _CT2 + ("preprocessor_config.json",)
_CT2_PAT = ("config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.*")
_SHERPA = ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt")

REGISTRY: dict[str, ModelSpec] = {
    "distil-large-v3": ModelSpec(
        "distil-large-v3", "ct2-whisper", "Systran/faster-distil-whisper-large-v3", "MIT",
        _CT2_128, _CT2_PAT, "int8_float16", "int8",
        notes="Default candidate. English only."),
    "distil-large-v3.5": ModelSpec(
        "distil-large-v3.5", "ct2-whisper", "distil-whisper/distil-large-v3.5-ct2", "MIT",
        _CT2_128, _CT2_PAT, "int8_float16", "int8",
        notes="Newer distil release (needs faster-whisper >= 1.2.0). Benchmark-only extra candidate."),
    "small.en": ModelSpec(
        "small.en", "ct2-whisper", "Systran/faster-whisper-small.en", "MIT",
        _CT2, _CT2_PAT, "float16", "int8", notes="GPU fallback."),
    "base.en": ModelSpec(
        "base.en", "ct2-whisper", "Systran/faster-whisper-base.en", "MIT",
        _CT2, _CT2_PAT, "float16", "int8", notes="CPU fallback."),
    "parakeet-tdt-0.6b-v2": ModelSpec(
        "parakeet-tdt-0.6b-v2", "sherpa-transducer",
        "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8", "CC-BY-4.0 (attribution)",
        _SHERPA, ("*.int8.onnx", "tokens.txt"), None, "int8", segment_timestamps=False,
        notes="Benchmark-only. ONNX int8 via sherpa-onnx, runs on CPU in this setup."),
}


def resolve_device(requested: str) -> str:
    """'auto' -> 'cuda' if CTranslate2 can see a GPU, else 'cpu'."""
    if requested in ("cpu", "cuda"):
        return requested
    from . import cuda_libs

    cuda_libs.setup()
    try:
        import ctranslate2

        return "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    except Exception:
        return "cpu"
