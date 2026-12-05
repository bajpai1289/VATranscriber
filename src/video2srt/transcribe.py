"""The speech recogniser: a thin wrapper around faster-whisper.

Keeping it in its own small class means that a different engine could replace it later without
touching the rest of the program: anything with a .transcribe(audio) -> list[Seg] method works.
"""
from __future__ import annotations

from . import cuda_libs
from .config import UserError, models_root
from .models import REGISTRY, resolve_device
from .segmenter import Seg


class WhisperBackend:
    def __init__(self, model_name: str, device: str = "auto", models_dir: str | None = None):
        if model_name not in REGISTRY:
            raise UserError(f"Unknown model '{model_name}'. Known: {', '.join(REGISTRY)}")
        spec = REGISTRY[model_name]
        folder = models_root(models_dir) / model_name
        if not all((folder / f).is_file() for f in spec.required_files):
            raise UserError(f"Model '{model_name}' is not in {folder}.\n"
                            f"Download it once (online) with: python tools/download_models.py {model_name}")

        cuda_libs.setup()                      # must happen BEFORE importing faster_whisper
        from faster_whisper import WhisperModel

        chosen = resolve_device(device)
        try:
            self.model = self._load(WhisperModel, folder, chosen, spec)
            self.device = chosen
        except Exception as error:
            if device != "auto" or chosen == "cpu":
                raise                          # the user asked for this device explicitly: do not hide the error
            print(f"  GPU load failed ({error}); falling back to CPU.")
            self.model = self._load(WhisperModel, folder, "cpu", spec)
            self.device = "cpu"

    @staticmethod
    def _load(WhisperModel, folder, device, spec):
        # float16 on GPU, int8 on CPU: the right "number format" for each (from models.py)
        compute = (spec.gpu_compute if device == "cuda" else spec.cpu_compute) or "int8"
        return WhisperModel(str(folder), device=device, compute_type=compute, local_files_only=True)

    def transcribe(self, audio) -> list[Seg]:
        """audio: float32 numpy array, 16 kHz mono. Returns segments with times relative to its start."""
        segments, _info = self.model.transcribe(
            audio,
            language="en",
            beam_size=5,
            vad_filter=True,                       # Silero VAD: skip stretches with no speech
            vad_parameters={"min_silence_duration_ms": 500},
            condition_on_previous_text=False,      # do not feed old text back in: stops repeat-loops
            compression_ratio_threshold=2.4,       # text that is too repetitive is treated as a failure...
            log_prob_threshold=-1.0,               # ...and so is text the model is unsure about
            no_speech_threshold=0.6,               # ...and silence that the model thinks is "no speech"
        )
        # `segments` is lazy: the real work happens while we loop over it
        return [Seg(s.start, s.end, s.text.strip()) for s in segments if s.text.strip()]
