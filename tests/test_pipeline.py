#!/usr/bin/env python3
"""End-to-end check with a piece whose every note is known: "Greensleeves" (traditional), played by a simple string model.
Run with the skill's Python:  python tests/test_pipeline.py [OUT_FOLDER]"""
import json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
OPEN, EIGHTH = [64, 59, 55, 50, 45, 40], .33
# one list per bar of 6/8: (eighth, string/fret ...)
AM = [(0, "2/1 5/0"), (1, "4/2"), (2, "2/3"), (3, "1/0 5/0"), (4.5, "1/1"), (5, "1/0")]
G = [(0, "2/3 6/3"), (1, "4/0"), (2, "2/0"), (3, "3/0 6/3"), (4.5, "3/2"), (5, "2/0")]
BARS = [AM, G, [(0, "2/1 5/0"), (1, "4/2"), (2, "3/2"), (3, "3/2 5/0"), (4.5, "3/1"), (5, "3/2")], [(0, "2/0 6/0"), (1, "4/2"), (2, "3/1"), (3, "4/2 6/0"), (5, "3/2")],
        AM, G, [(0, "2/1 5/0"), (1.5, "2/0"), (2, "3/2"), (3, "3/1 6/0"), (4.5, "4/4"), (5, "3/1")], [(0, "3/2 4/2 5/0"), (3, "1/0 2/1 3/2 4/2 5/0")]]
CHORDS = ["Am", "G", "Am", "E", "Am", "G", "Am", "Am"]


def pluck(p, dur, sr, rng):
    n = int(sr / (440 * 2 ** ((p - 69) / 12)) - .5)
    out, buf = np.zeros(int(dur * sr)), np.convolve(rng.uniform(-1, 1, n + 8), np.ones(9) / 9, "valid")[:n]
    for i in range(0, len(out), n):
        out[i:i + n] = buf[:len(out) - i]
        buf = .996 * (.5 * buf + .5 * np.roll(buf, 1))
    out *= np.minimum(1, np.arange(len(out)) / 40)
    out[-800:] *= np.linspace(1, 0, 800)
    return out


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp())
    out.mkdir(parents=True, exist_ok=True)
    sr, rng, truth, start = 44100, np.random.default_rng(1), [], .5 + EIGHTH
    ev = [(start - EIGHTH, "3/2")] + [(start + (6 * b + e) * EIGHTH, s) for b, bar in enumerate(BARS) for e, s in bar]
    end = start + 6 * len(BARS) * EIGHTH
    x = np.zeros(int((end + 1) * sr))
    for i, (t, s) in enumerate(ev):
        for sf in s.split():
            k, f = map(int, sf.split("/"))
            stop = next((u for u, q in ev[i + 1:] if any(z[0] == sf[0] for z in q.split())), end)
            truth.append((t, OPEN[k - 1] + f))
            y = pluck(OPEN[k - 1] + f, min(stop - t, 2.5), sr, rng)
            x[int(t * sr):int(t * sr) + len(y)] += y
    wavfile.write(out / "greensleeves.wav", sr, (x / abs(x).max() * 30000).astype("i2"))
    run = lambda f, *a: subprocess.run([sys.executable, str(ROOT / "scripts" / f), *map(str, a)], check=True, capture_output=True, text=True).stdout
    print(run("transcribe.py", out / "greensleeves.wav", "--work", out).strip())
    N = [n for n in json.loads((out / "notes.json").read_text())["notes"] if "ghost" not in n]
    hit = lambda t, p, L: any(q == p and abs(u - t) < .05 for u, q in L)
    got = [(n["t"], n["p"]) for n in N]
    found, extra = sum(hit(t, p, got) for t, p in truth), sum(not hit(t, p, truth) for t, p in got)
    print(f"found {found} of {len(truth)} notes, {extra} extra")
    # the usual misses are notes exactly an octave above a bass note struck at the same moment
    assert found >= .9 * len(truth) and extra <= .05 * len(truth)
    bar = [round(start + 6 * b * EIGHTH, 2) for b in range(len(BARS) + 1)]
    (out / "song.json").write_text(json.dumps({"title": "Greensleeves", "subtitle": "Traditional, for solo guitar", "credits": "Traditional", "time": "6/8", "downbeats": bar,
                                               "drop": [n["id"] for n in N if not hit(n["t"], n["p"], truth)], "chords": list(zip(bar, CHORDS)), "sections": {"1": "A"}}))
    print(run("fingers.py", out).strip())
    run("score.py", out)
    score = json.loads((out / "score.json").read_text())
    for b, bar in zip(score["bars"][1:], BARS):  # written rhythm must equal the played rhythm
        heard = [round(3 * j + 3 * s / q["sub"], 2) for j, q in enumerate(b["beats"]) for s in q["slots"]]
        assert heard == [e for e, _ in bar], (b["num"], heard)
    for b in score["bars"]:  # what is printed must sound the pitch that was heard, on separate strings
        for e in (e for q in b["beats"] for e in q["ev"]):
            assert all(OPEN[n["s"] - 1] + n["f"] == n["p"] for n in e["n"]) and len({n["s"] for n in e["n"]}) == len(e["n"])
    print(run("engrave.py", out, out / "greensleeves.pdf").strip())
    print("all checks passed")


if __name__ == "__main__":
    main()
