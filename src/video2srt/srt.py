"""Write cues to a .srt file.

SRT format, repeated for each subtitle:
    1
    00:00:01,000 --> 00:00:03,500
    Text on one or two lines
    <blank line>
"""
from __future__ import annotations

from pathlib import Path

from .segmenter import Cue


def timestamp(seconds: float) -> str:
    """12.3456 -> '00:00:12,346'  (hours:minutes:seconds,milliseconds)"""
    total_ms = round(max(seconds, 0.0) * 1000)
    hours, rest = divmod(total_ms, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    secs, ms = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def write_srt(cues: list[Cue], path: str | Path) -> None:
    lines = []
    for number, cue in enumerate(cues, start=1):
        lines.append(f"{number}\n{timestamp(cue.start)} --> {timestamp(cue.end)}\n{cue.text}\n")
    Path(path).write_text("\n".join(lines), encoding="utf-8", newline="\n")
