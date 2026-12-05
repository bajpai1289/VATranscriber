"""Turn raw Whisper segments into readable subtitle cues.

Whisper hands us "segments": a start time, an end time and some text. A segment can be too long to
read comfortably, contain junk like [MUSIC], or repeat itself. This file fixes that in 4 steps:

    clean the text -> drop repeated segments -> split long ones -> fix the timing

All the limits live in the constants right below, so they are easy to tweak.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

MAX_CHARS_PER_LINE = 42   # about what fits comfortably on a phone screen
MAX_LINES = 2             # (the wrap() function below is written for exactly 2)
MIN_DURATION = 1.2        # seconds: shorter than this is too quick to read
MAX_DURATION = 7.0        # seconds: longer than this and the text sits there too long
MIN_GAP = 0.08            # seconds of blank screen between two cues
MAX_SECONDS_PER_CHAR = 0.15  # see split_segment(): protects against segments padded with silence


@dataclass
class Seg:
    """What the speech recogniser gives us."""
    start: float
    end: float
    text: str


@dataclass
class Cue:
    """One subtitle on screen. `text` may contain a newline (2-line subtitle)."""
    start: float
    end: float
    text: str


# ---------------------------------------------------------------- step 1: clean the text
# Matches [MUSIC], (applause), and the music-note symbols.
_NON_SPEECH = re.compile(r"\[[^\]]*\]|\([^)]*\)|[\u266a\u266b]+")


def clean_text(text: str) -> str:
    text = _NON_SPEECH.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)   # "hello ." -> "hello."
    return text


# ---------------------------------------------------------------- step 2: drop repeats
def drop_repeats(segs: list[Seg], keep: int = 2) -> list[Seg]:
    """Whisper sometimes gets stuck and prints the same line over and over ("hallucination loop").
    Allow a line to appear `keep` times in a row, drop the rest."""
    out, run, previous = [], 0, None
    for s in segs:
        key = s.text.lower()
        run = run + 1 if key == previous else 1
        previous = key
        if run <= keep:
            out.append(s)
    return out


# ---------------------------------------------------------------- step 3: split long segments
def wrap(text: str) -> str | None:
    """Break text into 1 or 2 lines of at most 42 characters.
    Returns None if that is impossible. Chooses the most evenly balanced break."""
    if len(text) <= MAX_CHARS_PER_LINE:
        return text
    words = text.split(" ")
    best = None
    for i in range(1, len(words)):                      # try every possible break point
        first, second = " ".join(words[:i]), " ".join(words[i:])
        if len(first) <= MAX_CHARS_PER_LINE and len(second) <= MAX_CHARS_PER_LINE:
            unevenness = abs(len(first) - len(second))
            if best is None or unevenness < best[0]:
                best = (unevenness, first + "\n" + second)
    return best[1] if best else None


def _fits(text: str, seconds_per_char: float) -> bool:
    """Is this a legal single subtitle? (fits in 2 lines AND is not on screen too long)"""
    return wrap(text) is not None and len(text) * seconds_per_char <= MAX_DURATION


def _last_good_break(words: list[str]) -> int:
    """Where to cut a too-long run of words. Prefer just after a sentence end (. ! ?), otherwise
    after a comma-like mark, but only if that leaves at least half the words in the first piece.
    Returns the number of words to keep in the first piece, or 0 meaning 'no good place'."""
    for marks in (".!?", ",;:"):
        for i in range(len(words), len(words) // 2, -1):
            if words[i - 1][-1] in marks:
                return i
    return 0


def split_text(text: str, seconds_per_char: float) -> list[str]:
    """Greedily add words to the current piece; when it stops fitting, close the piece."""
    pieces, current = [], []
    for word in text.split():
        trial = current + [word]
        if current and not _fits(" ".join(trial), seconds_per_char):
            cut = _last_good_break(current)
            if cut:                                     # cut at a natural pause
                pieces.append(" ".join(current[:cut]))
                current = current[cut:] + [word]
            else:                                       # no natural pause: just cut here
                pieces.append(" ".join(current))
                current = [word]
        else:
            current = trial
    if current:
        pieces.append(" ".join(current))
    return pieces


def split_segment(seg: Seg) -> list[Cue]:
    """One Seg -> one or more Cues. Whisper gives no word timings here, so when we split we share
    the time between the pieces in proportion to how many characters each has."""
    duration = max(seg.end - seg.start, 0.01)
    # Some segments are stretched over silence (e.g. 4 words "lasting" 20 s). Cap the duration so
    # the subtitle does not hang on screen long after the speech ended.
    duration = min(duration, max(MIN_DURATION, MAX_SECONDS_PER_CHAR * len(seg.text)))
    seconds_per_char = duration / len(seg.text)

    pieces = split_text(seg.text, seconds_per_char)
    total_chars = sum(len(p) for p in pieces)
    cues, t = [], seg.start
    for piece in pieces:
        piece_duration = duration * len(piece) / total_chars
        cues.append(Cue(t, t + piece_duration, wrap(piece) or piece))
        t += piece_duration
    return cues


# ---------------------------------------------------------------- step 4: fix timing
def fix_timing(cues: list[Cue]) -> list[Cue]:
    """Make sure cues never overlap and none flashes by too quickly."""
    for i, cue in enumerate(cues):
        if i > 0:                                       # start only after the previous cue ended
            cue.start = max(cue.start, cues[i - 1].end + MIN_GAP)
        cue.end = max(cue.end, cue.start + 0.3)
        if cue.end - cue.start < MIN_DURATION:          # too short: hold it longer...
            room = cues[i + 1].start - MIN_GAP if i + 1 < len(cues) else float("inf")
            cue.end = max(cue.end, min(cue.start + MIN_DURATION, room))   # ...but never into the next cue
    return cues


# ---------------------------------------------------------------- all steps together
def build_cues(segs: list[Seg]) -> list[Cue]:
    cleaned = []
    for s in segs:
        text = clean_text(s.text)
        if re.search(r"\w", text):                      # skip segments with no real words left
            cleaned.append(Seg(s.start, s.end, text))
    cues: list[Cue] = []
    for s in drop_repeats(cleaned):
        cues.extend(split_segment(s))
    return fix_timing(cues)
