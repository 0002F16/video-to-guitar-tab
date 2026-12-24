#!/usr/bin/env python3
"""List evidence for hammer-ons, pull-offs, slides, bends and vibrato. Prints only; decisions go into song.json."""
import sys
from pathlib import Path
import numpy as np
from common import load


def pitch_track(x, sr, n):
    """Cents above the fretted note, every 15 ms, from the 2nd harmonic. None when it is not clean."""
    f0, T = 440 * 2 ** ((n["p"] - 69) / 12), np.arange(n["t"] + .05, min(n["off"], n["t"] + 1.6) - .05, .015)
    if len(T) < 14: return None
    k, h, out = int(.06 * sr), 2, []
    w, tt, grid = np.hanning(k), np.arange(k) / sr, np.arange(-90, 261, 6)
    B = np.exp(-2j * np.pi * np.outer(f0 * h * 2 ** (grid / 1200), tt)) * w
    for t in T:
        y = x[int(t * sr):][:k]
        if len(y) < k: break
        a = abs(B @ y)
        i = int(a.argmax())
        if not 0 < i < len(a) - 1 or a[i] < 2.5 * np.median(a): out.append(np.nan)
        else: out.append(grid[i])
    v = np.array(out)
    if np.isnan(v).mean() > .2: return None
    return np.interp(np.arange(len(v)), np.where(~np.isnan(v))[0], v[~np.isnan(v)])


def main(work):
    from scipy.io import wavfile
    N, prev, plucked, cand = sorted(load(work, "fingers.json"), key=lambda n: n["t"]), {}, [], []
    lastn = None
    for i, n in enumerate(N):
        alone = all(abs(m["t"] - n["t"]) > .045 or m is n for m in N[max(0, i - 6):i + 7])
        q = prev.get(n["s"])
        if alone and lastn and lastn["s"] != n["s"]: plucked.append(sum(n["noise"]))  # a new string is always plucked
        if alone and q and q["f"] != n["f"] and abs(q["f"] - n["f"]) <= 4 and .03 < n["t"] - q["t"] < .6 and q["off"] > n["t"] - .06: cand.append((q, n))
        prev[n["s"]] = lastn = n
    print(f"Slurs. Attack noise compared with {len(plucked)} surely plucked notes; 10% means only 1 in 10 plucked notes is this quiet.")
    if len(plucked) < 12: print("  too few plucked notes to compare: judge by speed and context only")
    rows = [(100 * np.mean(np.array(plucked) <= sum(n["noise"])) if plucked else 50, q, n) for q, n in cand]
    hit = [r for r in rows if r[0] <= 12]
    for r, q, n in sorted(hit, key=lambda r: r[2]["t"]):
        kind = "H" if n["f"] > q["f"] else "P"
        print(f"  #{n['id']} {n['t']:.2f}s {n['name']} string {n['s']}, fret {q['f']}->{n['f']}, {1000 * (n['t'] - q['t']):.0f} ms after: {kind} or S, quieter than {100 - r:.0f}% of plucked notes")
    print(f"  {len(hit)} of {len(cand)} candidates; {.12 * len(cand):.0f} would appear by chance alone")
    sr, x = wavfile.read(Path(work) / "audio.wav")
    x, off = x.astype("f4") / 32768, load(work, "notes.json")["cents"]
    print("Bends and vibrato (cents above the fretted pitch):")
    for n in N:
        end = min(n["off"], n["t"] + 1.6)
        clash = lambda m: m is not n and m["t"] < end and m["off"] > n["t"] - .1 and any(-1.8 < m["p"] + 12 * np.log2(h) - n["p"] - 12 < 3.2 for h in range(1, 7))
        if any(clash(m) for m in N): continue  # another note shares this frequency range
        v = pitch_track(x, sr, n)
        if v is None: continue
        v = v - off
        top, start = np.percentile(v, 85), np.median(v[:4])
        s = v - np.convolve(np.pad(v, 7, "edge"), np.ones(15) / 15, "valid")
        F = abs(np.fft.rfft(s * np.hanning(len(s)), 256)); fr = np.fft.rfftfreq(256, .015)
        band = (fr > 3.5) & (fr < 8.5)
        if top - start > 70: print(f"  #{n['id']} {n['t']:.2f}s {n['name']}: rises about {top - start:.0f}: bend ({'B1/2' if top - start < 150 else 'B1'}) or slide?")
        elif len(v) > 25 and s.std() > 8 and F[band].max() > .8 * F.max(): print(f"  #{n['id']} {n['t']:.2f}s {n['name']}: wobbles +-{1.4 * s.std():.0f} at {fr[band][F[band].argmax()]:.1f} per second: vibrato (V)?")


if __name__ == "__main__":
    if len(sys.argv) != 2: sys.exit(__doc__)
    main(sys.argv[1])
