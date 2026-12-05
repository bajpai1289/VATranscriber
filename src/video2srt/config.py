"""Paths and offline environment."""
from __future__ import annotations

import os
from pathlib import Path

class UserError(RuntimeError):
    """An error whose message is meant to be shown to the user as-is (no traceback)."""


OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "DO_NOT_TRACK": "1",
}


def apply_offline_env() -> None:
    os.environ.update(OFFLINE_ENV)


def _default_dir(name: str) -> Path:
    root = Path(__file__).resolve().parents[2]  # project root in a source checkout / editable install
    return root / name if (root / "pyproject.toml").exists() else Path.cwd() / name


def models_root(override: str | os.PathLike | None = None) -> Path:
    if override:
        return Path(override).expanduser().resolve()
    env = os.environ.get("VIDEO2SRT_MODELS")
    return Path(env).expanduser().resolve() if env else _default_dir("models")


def work_root(override: str | os.PathLike | None = None) -> Path:
    if override:
        return Path(override).expanduser().resolve()
    env = os.environ.get("VIDEO2SRT_WORKDIR")
    return Path(env).expanduser().resolve() if env else _default_dir("work")
