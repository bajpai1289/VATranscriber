"""Make pip-installed NVIDIA runtime libs (cuBLAS / cuDNN) loadable by CTranslate2.

Call setup() BEFORE importing ctranslate2 / faster_whisper. Works from inside Python, so you do
not need to export LD_LIBRARY_PATH (Linux) or touch PATH (Windows) before launching.
"""
from __future__ import annotations

import ctypes
import importlib.util
import os
import sys
from pathlib import Path

IS_WIN = sys.platform == "win32"
_PATTERNS = {
    "cublas": ("cublasLt64_*.dll", "cublas64_*.dll") if IS_WIN else ("libcublasLt.so.*", "libcublas.so.*"),
    "cudnn": ("cudnn64_*.dll",) if IS_WIN else ("libcudnn.so.*",),
}
_dll_handles: list = []
_report: dict | None = None


def _package_dir(name: str) -> Path | None:
    try:
        spec = importlib.util.find_spec(f"nvidia.{name}")
    except (ModuleNotFoundError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    for loc in spec.submodule_search_locations:
        d = Path(loc) / ("bin" if IS_WIN else "lib")
        if d.is_dir():
            return d
    return None


def setup(force: bool = False) -> dict:
    """Idempotent. Returns {lib: {dir, loaded[], errors[]}}."""
    global _report
    if _report is not None and not force:
        return _report
    report: dict = {}
    for name, patterns in _PATTERNS.items():
        d = _package_dir(name)
        entry = {"dir": str(d) if d else None, "loaded": [], "errors": []}
        report[name] = entry
        if d is None:
            continue
        if IS_WIN:
            _dll_handles.append(os.add_dll_directory(str(d)))
            os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")
        for pat in patterns:
            for lib in sorted(d.glob(pat)):
                try:
                    if IS_WIN:
                        ctypes.WinDLL(str(lib))
                    else:
                        ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
                    entry["loaded"].append(lib.name)
                except OSError as e:
                    entry["errors"].append(f"{lib.name}: {e}")
    _report = report
    return report
