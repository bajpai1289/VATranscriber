#!/usr/bin/env python
"""ONLINE helper -- the ONLY part of this project that touches the network.

Downloads model files from Hugging Face into models/<name>/ and writes MANIFEST.json (commit + size +
SHA-256 per file) so `video2srt doctor` can verify them later. Only allow-listed files are fetched:
CTranslate2 `model.bin` + JSON/text tokenizer/config files, or ONNX files for Parakeet. No pickles,
no Python code, no trust_remote_code.

    python tools/download_models.py distil-large-v3 small.en base.en
    python tools/download_models.py --list
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.pop("HF_HUB_OFFLINE", None)  # this script is meant to be online

from huggingface_hub import HfApi, snapshot_download  # noqa: E402

from video2srt.config import models_root  # noqa: E402
from video2srt.models import REGISTRY  # noqa: E402


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--models-dir")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list or not a.names:
        for n, s in REGISTRY.items():
            print(f"{n:24} {s.license:24} {s.repo}")
        return 0
    root = models_root(a.models_dir)
    for n in a.names:
        spec = REGISTRY[n]
        dest = root / n
        print(f"== {n}  <-  {spec.repo}  ({spec.license})")
        snapshot_download(repo_id=spec.repo, local_dir=str(dest), allow_patterns=list(spec.allow_patterns))
        missing = [f for f in spec.required_files if not (dest / f).is_file()]
        if missing:
            print(f"   ERROR: repo did not provide {missing}", file=sys.stderr)
            return 1
        sha = HfApi().model_info(spec.repo).sha
        files = {str(p.relative_to(dest)).replace("\\", "/"): {"size": p.stat().st_size, "sha256": sha256(p)}
                 for p in sorted(dest.rglob("*")) if p.is_file() and p.name != "MANIFEST.json"
                 and ".cache" not in p.parts}
        (dest / "MANIFEST.json").write_text(json.dumps({"repo": spec.repo, "commit": sha, "files": files}, indent=2))
        print(f"   ok: {len(files)} files, commit {sha[:10]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
