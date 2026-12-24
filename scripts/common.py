"""Shared helpers."""
import json, os
from pathlib import Path

HOME = Path(os.environ.get("GUITAR_TAB_HOME", Path.home() / ".cache" / "video-to-guitar-tab"))
MODEL = HOME / "guitar-gaps.pth"
NAMES = "C C# D Eb E F F# G Ab A Bb B".split()
STANDARD = ["E2", "A2", "D3", "G3", "B3", "E4"]


def name(p):
    return f"{NAMES[p % 12]}{p // 12 - 1}"


def midi(s):
    """'F#4', 'Gb4' or 66 -> 66"""
    if isinstance(s, int):
        return s
    i = 1
    v = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[s[0].upper()]
    while s[i] in "#b":
        v += 1 if s[i] == "#" else -1
        i += 1
    return v + 12 * (int(s[i:]) + 1)


def load(work, f, default=None):
    p = Path(work) / f
    if not p.exists() and default is not None:
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def save(work, f, data):
    (Path(work) / f).write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


def tuning(cfg):
    """Open-string pitches, low to high, including the capo."""
    t = [midi(x) + int(cfg.get("capo", 0)) for x in cfg.get("tuning", STANDARD)]
    assert len(t) == 6, "tuning needs six notes, low string first"
    return t
