"""Split a long recording into blocks of about 5 minutes, cutting only where it is quiet.

Why blocks? A 1-hour video is too long to hand to the model at once. Working block by block keeps
memory constant, and each finished block can be saved so a crash does not lose everything.

Why cut at quiet moments? If we cut in the middle of a word, the model hears half a word at the end
of one block and half at the start of the next, and both halves are transcribed badly.
"""
from __future__ import annotations

import numpy as np

from .audio import SAMPLE_RATE, AudioStore

FRAME_SECONDS = 0.1   # we measure loudness in 0.1 s slices


def quietest_moment(store: AudioStore, near: float, radius: float) -> float:
    """Time (in seconds) of the quietest 0.1 s slice within `radius` seconds of `near`."""
    start = max(0.0, near - radius)
    audio = store.read(start, min(store.duration, near + radius))
    slice_len = int(FRAME_SECONDS * SAMPLE_RATE)
    n_slices = len(audio) // slice_len
    if n_slices == 0:
        return near
    slices = audio[: n_slices * slice_len].reshape(n_slices, slice_len)
    loudness = np.sqrt((slices ** 2).mean(axis=1))      # RMS = average loudness of each slice
    return start + (int(np.argmin(loudness)) + 0.5) * FRAME_SECONDS


def plan_blocks(store: AudioStore, target: float = 300.0, radius: float = 20.0) -> list[tuple[float, float]]:
    """Return [(start, end), ...] covering the whole recording. Blocks do not overlap."""
    total = store.duration
    cuts = [0.0]
    # keep cutting while a decent amount (> 60 s) would remain after the next cut
    while total - (cuts[-1] + target) > 60:
        cuts.append(quietest_moment(store, cuts[-1] + target, radius))
    cuts.append(total)
    return list(zip(cuts[:-1], cuts[1:]))
