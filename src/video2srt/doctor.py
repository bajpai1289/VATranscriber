"""`video2srt doctor`: checks the GPU path and the (guaranteed) CPU path; says exactly what is missing."""
from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from . import cuda_libs
from .config import apply_offline_env, models_root
from .models import REGISTRY

OK, WARN, FAIL, INFO = "ok", "warn", "fail", "info"
_TAG = {OK: "[ OK ]", WARN: "[WARN]", FAIL: "[FAIL]", INFO: "[info]"}
_WIN = sys.platform == "win32"

# model -> (role, scope, severity when missing)
_ROLES = {
    "distil-large-v3": ("GPU default", "gpu", FAIL),
    "small.en": ("GPU fallback", "gpu", WARN),
    "base.en": ("CPU fallback", "cpu", FAIL),
}


@dataclass
class Check:
    name: str
    status: str
    detail: str = ""
    fix: str = ""
    scope: str = "common"  # common | gpu | cpu


def _ver(pkg: str) -> str | None:
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def _run(cmd: list[str], timeout: int = 20) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


# ---------------------------------------------------------------- individual checks
def check_python() -> Check:
    v = sys.version_info
    ok = (3, 10) <= (v.major, v.minor) < (3, 14)
    return Check("Python", OK if ok else FAIL,
                 f"{platform.python_version()} on {platform.system()} {platform.machine()} (venv: {sys.prefix != sys.base_prefix})",
                 "" if ok else "Use Python 3.10-3.13 (3.12 recommended).")


def check_ffmpeg() -> list[Check]:
    out = []
    for b in ("ffmpeg", "ffprobe"):
        p = shutil.which(b)
        if not p:
            out.append(Check(b, FAIL, "not on PATH",
                             "winget install Gyan.FFmpeg  (then reopen the terminal)" if _WIN
                             else "sudo apt install ffmpeg", "common"))
        else:
            first = _run([p, "-version"]).stdout.splitlines()[0]
            out.append(Check(b, OK, first, scope="common"))
    return out


def check_driver() -> tuple[list[Check], dict | None]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return [Check("NVIDIA driver", FAIL, "nvidia-smi not found",
                      "Install/update the NVIDIA driver (nvidia.com/drivers or your distro's package), reboot, "
                      "then run `nvidia-smi`.", "gpu")], None
    fields = "name,driver_version,memory.total,compute_cap"
    r = _run([exe, f"--query-gpu={fields}", "--format=csv,noheader,nounits"])
    if r.returncode != 0:  # older drivers lack compute_cap
        fields = "name,driver_version,memory.total"
        r = _run([exe, f"--query-gpu={fields}", "--format=csv,noheader,nounits"])
    if r.returncode != 0 or not r.stdout.strip():
        return [Check("NVIDIA driver", FAIL, (r.stderr or r.stdout).strip()[:300],
                      "nvidia-smi fails: driver not loaded/installed. Reboot or reinstall the driver.", "gpu")], None
    parts = [p.strip() for p in r.stdout.splitlines()[0].split(",")]
    gpu = {"name": parts[0], "driver": parts[1], "mem_mb": int(float(parts[2])),
           "cc": parts[3] if len(parts) > 3 else "?"}
    major = int(re.match(r"\d+", gpu["driver"]).group())
    checks = [Check("GPU", INFO, f"{gpu['name']}, {gpu['mem_mb']} MiB VRAM, compute capability {gpu['cc']}", scope="gpu")]
    if major < 525:
        checks.append(Check("NVIDIA driver", FAIL, f"{gpu['driver']} is too old for CUDA 12 runtime libs",
                            "Update the driver (>= 570 recommended for CUDA 12.8 libs).", "gpu"))
    elif major < 570:
        checks.append(Check("NVIDIA driver", WARN,
                            f"{gpu['driver']}: cuBLAS 12.8 officially pairs with >= 570; 525+ usually works via "
                            "CUDA minor-version compatibility. The smoke test below is the real judge.", scope="gpu"))
    else:
        checks.append(Check("NVIDIA driver", OK, gpu["driver"], scope="gpu"))
    if gpu["mem_mb"] <= 4608:
        checks.append(Check("VRAM budget", INFO,
                            "4 GB class: use int8_float16 for distil-large-v3, batch size <= 8, close other GPU apps "
                            "(browser/desktop also use VRAM).", scope="gpu"))
    return checks, gpu


def check_pip_cuda() -> list[Check]:
    rep = cuda_libs.setup()
    out = []
    for key, pkg, sev in (("cublas", "nvidia-cublas-cu12", FAIL), ("cudnn", "nvidia-cudnn-cu12", WARN)):
        r, ver = rep[key], _ver(pkg)
        if r["dir"] is None:
            extra = ("" if key == "cublas" else
                     " (CTranslate2 >= 4.6.3 reportedly no longer needs cuDNN for Whisper's conv layers, so this may "
                     "be harmless - the GPU smoke test decides.)")
            out.append(Check(pkg, sev, "not installed in this venv" + extra,
                             'pip install -e ".[cuda]"   (or: pip install ' + pkg + ")", "gpu"))
        elif r["errors"]:
            out.append(Check(pkg, FAIL, f"{ver}: " + "; ".join(r["errors"])[:300],
                             "Library found but will not load - check driver version and that the venv's Python is 64-bit.", "gpu"))
        elif not r["loaded"]:
            out.append(Check(pkg, WARN, f"{ver}: package present but no libraries matched in {r['dir']}", scope="gpu"))
        else:
            out.append(Check(pkg, OK, f"{ver} ({', '.join(r['loaded'])})", scope="gpu"))
    return out


def check_ct2() -> tuple[list[Check], bool, bool]:
    """Returns (checks, ct2_importable, cuda_visible)."""
    out: list[Check] = []
    try:
        import ctranslate2 as ct2
    except Exception as e:
        return [Check("ctranslate2", FAIL, f"import failed: {e}", 'pip install -e ".[cuda]"', "common")], False, False
    out.append(Check("ctranslate2", OK, ct2.__version__, scope="common"))
    fw = _ver("faster-whisper")
    out.append(Check("faster-whisper", OK if fw else FAIL, fw or "not installed",
                     "" if fw else "pip install faster-whisper==1.2.1", "common"))
    cpu_types = set(ct2.get_supported_compute_types("cpu"))
    out.append(Check("CPU compute types", OK if "int8" in cpu_types else FAIL, ", ".join(sorted(cpu_types)), scope="cpu"))
    try:
        n = ct2.get_cuda_device_count()
    except Exception as e:
        n = 0
        out.append(Check("CTranslate2 GPU visibility", FAIL, f"error: {e}", "Fix the CUDA lib checks above first.", "gpu"))
        return out, True, False
    if n == 0:
        out.append(Check("CTranslate2 GPU visibility", FAIL, "0 CUDA devices visible to CTranslate2",
                         "Usually: driver missing/old, or cuBLAS not loadable (see checks above). CPU still works.", "gpu"))
        return out, True, False
    types = set(ct2.get_supported_compute_types("cuda"))
    need = {"int8_float16", "float16"}
    out.append(Check("CTranslate2 GPU visibility", OK if need <= types else WARN,
                     f"{n} device(s); compute types: {', '.join(sorted(types))}", scope="gpu"))
    return out, True, True


def check_vad_asset() -> Check:
    try:
        import faster_whisper
        files = sorted((Path(faster_whisper.__file__).parent / "assets").glob("*.onnx"))
    except Exception as e:
        return Check("Silero VAD (bundled)", FAIL, str(e), scope="common")
    if not files:
        return Check("Silero VAD (bundled)", FAIL, "no *.onnx in faster_whisper/assets",
                     "pip install --force-reinstall faster-whisper==1.2.1", "common")
    try:
        import onnxruntime
        return Check("Silero VAD (bundled)", OK, f"{files[0].name}, onnxruntime {onnxruntime.__version__}", scope="common")
    except Exception as e:
        return Check("Silero VAD (bundled)", FAIL, f"onnxruntime import failed: {e}", "pip install onnxruntime", "common")


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def check_models(root: Path, hashes: bool) -> list[Check]:
    out = []
    for name, spec in REGISTRY.items():
        role, scope, sev = _ROLES.get(name, ("bench candidate", "bench", INFO))
        label = f"model {name} [{role}]"
        d = root / name
        missing = [f for f in spec.required_files if not (d / f).is_file()]
        if not d.is_dir() or missing:
            out.append(Check(label, sev if sev != INFO else INFO,
                             f"missing {'directory' if not d.is_dir() else ', '.join(missing)} in {d}",
                             f"(online, once) python tools/download_models.py {name}", scope))
            continue
        mf = d / "MANIFEST.json"
        if not mf.is_file():
            out.append(Check(label, WARN, "present, but no MANIFEST.json (integrity unverified)",
                             f"re-run: python tools/download_models.py {name}", scope))
            continue
        bad = []
        for rel, meta in json.loads(mf.read_text())["files"].items():
            p = d / rel
            if not p.is_file() or p.stat().st_size != meta["size"]:
                bad.append(rel)
            elif hashes and _sha256(p) != meta["sha256"]:
                bad.append(rel + " (hash)")
        if bad:
            out.append(Check(label, FAIL, "integrity problem: " + ", ".join(bad),
                             f"re-run: python tools/download_models.py {name}", scope))
        else:
            out.append(Check(label, OK, f"{d} ({'hashes' if hashes else 'sizes'} verified, {spec.license})", scope=scope))
    return out


# ---------------------------------------------------------------- smoke tests (separate process)
def smoke_main(argv: list[str]) -> None:
    model_dir, device, compute = argv
    apply_offline_env()
    cuda_libs.setup()
    import time

    import numpy as np
    from faster_whisper import WhisperModel

    t0 = time.perf_counter()
    m = WhisperModel(model_dir, device=device, compute_type=compute, local_files_only=True)
    audio = (np.random.default_rng(0).standard_normal(16000 * 4) * 0.01).astype(np.float32)
    segs, _ = m.transcribe(audio, language="en", beam_size=1, vad_filter=False, condition_on_previous_text=False)
    list(segs)
    print(f"SMOKE_OK {time.perf_counter() - t0:.1f}s")


def _smoke(model_dir: Path, device: str, compute: str) -> tuple[bool, str]:
    # Subprocess: a broken CUDA library can abort the interpreter instead of raising.
    code = "import sys; from video2srt.doctor import smoke_main; smoke_main(sys.argv[1:])"
    try:
        r = subprocess.run([sys.executable, "-c", code, str(model_dir), device, compute],
                           capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return False, "timed out after 300 s"
    if r.returncode == 0 and "SMOKE_OK" in r.stdout:
        return True, r.stdout.strip().splitlines()[-1]
    tail = (r.stderr or r.stdout).strip().splitlines()[-4:]
    return False, f"exit {r.returncode}: " + " | ".join(tail)[:500]


def _first_present(root: Path, names: list[str]) -> str | None:
    for n in names:
        s = REGISTRY[n]
        if all((root / n / f).is_file() for f in s.required_files):
            return n
    return None


# ---------------------------------------------------------------- entry point
def run(models_dir: str | None = None, hashes: bool = False, smoke: bool = True, strict_gpu: bool = False) -> int:
    root = models_root(models_dir)
    checks: list[Check] = [check_python()]
    checks += check_ffmpeg()
    drv, gpu = check_driver()
    checks += drv
    checks += check_pip_cuda()
    ct2_checks, ct2_ok, cuda_visible = check_ct2()
    checks += ct2_checks
    if ct2_ok:
        checks.append(check_vad_asset())
    checks += check_models(root, hashes)

    if smoke and ct2_ok:
        cpu_m = _first_present(root, ["base.en", "small.en", "distil-large-v3"])
        if cpu_m:
            ok, msg = _smoke(root / cpu_m, "cpu", "int8")
            checks.append(Check(f"CPU smoke test ({cpu_m}, int8)", OK if ok else FAIL, msg,
                                "" if ok else "CPU path is the guaranteed fallback - this must pass.", "cpu"))
        if cuda_visible:
            gm = _first_present(root, ["small.en", "distil-large-v3"])
            if gm:
                comp = REGISTRY[gm].gpu_compute or "float16"
                ok, msg = _smoke(root / gm, "cuda", comp)
                checks.append(Check(f"GPU smoke test ({gm}, {comp})", OK if ok else FAIL, msg,
                                    "" if ok else "Load/run on GPU failed: see cuBLAS/cuDNN/driver checks above.", "gpu"))
            else:
                checks.append(Check("GPU smoke test", WARN, "no GPU model downloaded yet - skipped", scope="gpu"))

    print(f"video2srt doctor   (models dir: {root})\n")
    for c in checks:
        print(f"{_TAG[c.status]} {c.name}" + (f": {c.detail}" if c.detail else ""))
        if c.fix and c.status in (FAIL, WARN):
            print(f"        fix: {c.fix}")

    def blockers(scopes: set[str]) -> list[str]:
        return [c.name for c in checks if c.status == FAIL and c.scope in scopes]

    cpu_b, gpu_b = blockers({"common", "cpu"}), blockers({"common", "gpu"})
    print("\n== Summary ==")
    print("CPU path :", "READY (guaranteed fallback)" if not cpu_b else "NOT READY -> " + "; ".join(cpu_b))
    print("GPU path :", "READY" if not gpu_b else "NOT READY -> " + "; ".join(gpu_b))
    if gpu_b and not cpu_b:
        print("          (the tool will still work on CPU with --device cpu)")
    return 1 if (cpu_b or (strict_gpu and gpu_b)) else 0
