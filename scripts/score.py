#!/usr/bin/env python3
"""Turn timed notes into bars and beats: WORK/fingers.json + song.json -> WORK/score.json, and print it for review.
  score.py WORK                       build and list every bar
  score.py WORK --beats [--bpm 90]    suggest downbeats to put into song.json"""
import argparse, math, re
import numpy as np
from common import NAMES, load, name, save

SIMPLE = {1: 0, 2: 0, 4: 0, 8: 1.1, 6: 1.1, 3: 1.0, 5: 1.5, 7: 2.2}  # subdivisions of a beat and how unusual they are
COMPOUND = {1: 0, 3: 0, 6: 0, 2: .8, 12: 1.2}
CHORDS = {"": "0 4 7", "5": "0 7", "6": "0 4 7 9", "6/9": "0 2 4 7 9", "7": "0 4 7 10", "9": "0 2 4 7 10", "11": "0 2 5 7 10", "13": "0 2 4 7 9 10",
          "maj7": "0 4 7 11", "maj9": "0 2 4 7 11", "maj13": "0 2 4 7 9 11", "maj7#11": "0 4 6 7 11", "maj7#5": "0 4 8 11", "add9": "0 2 4 7", "(add9)": "0 2 4 7",
          "m": "0 3 7", "m6": "0 3 7 9", "m7": "0 3 7 10", "m9": "0 2 3 7 10", "m11": "0 2 3 5 7 10", "m13": "0 2 3 7 9 10", "m(maj7)": "0 3 7 11", "m(add9)": "0 2 3 7", "madd9": "0 2 3 7",
          "sus2": "0 2 7", "sus4": "0 5 7", "7sus4": "0 5 7 10", "9sus4": "0 2 5 7 10", "13sus4": "0 2 5 7 9 10",
          "7b9": "0 1 4 7 10", "7#9": "0 3 4 7 10", "7#11": "0 4 6 7 10", "9#11": "0 2 4 6 7 10", "7b13": "0 4 7 8 10", "13b9": "0 1 4 7 9 10", "7#5": "0 4 8 10", "7b5": "0 4 6 10",
          "aug": "0 4 8", "dim": "0 3 6", "dim7": "0 3 6 9", "m7b5": "0 3 6 10"}


def chord_parts(sym):
    m = re.match(r"^\(?([A-G][#b]?)(.*?)(?:/([A-G][#b]?))?$", sym[:-1] if sym[0] == "(" and sym[-1] == ")" else sym)
    assert m, f"cannot read chord {sym!r}"
    return m[1], m[2], m[3] or ""


def pc(n):
    return ({"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[n[0]] + {"#": 1, "b": -1}.get(n[1:], 0)) % 12


def guess(notes):
    """Chord that best explains the notes; a hint to check, not a verdict."""
    w = np.zeros(12)
    for n in notes: w[n["p"] % 12] += min(1.5, n["off"] - n["t"]) + .1
    if (w > 0).sum() < 2: return "?"
    bass, best = min(notes, key=lambda n: n["p"])["p"] % 12, (-9, "?")
    for r in range(12):
        for q in ("", "m", "7", "m7", "maj7", "6", "m7b5", "dim7", "7sus4", "9", "m9", "maj9", "13", "7b9", "sus4", "5"):
            T = {(r + int(i)) % 12 for i in CHORDS[q].split()}
            s = sum(w[p] for p in T) - 1.2 * sum(w[p] for p in range(12) if p not in T) - .25 * w.sum() * sum(w[p] == 0 for p in T) / len(T) * 2 - .02 * len(T) * w.sum() + .25 * w.sum() * (r == bass)
            if s > best[0]: best = (s, NAMES[r] + q + ("" if r == bass else "/" + NAMES[bass]))
    return best[1]


def fit(ts, a, b, sub):
    """Best subdivision of the beat a..b for onsets ts: (cost, subdivision, slots)."""
    best = (9e9, 1, ())
    for s, c in sub.items():
        if len(ts) > s: continue
        front = {-1: (0, ())}
        for x in ((t - a) / (b - a) * s for t in ts):
            nxt = {}
            for last, (co, pa) in front.items():
                for sl in range(last + 1, s):
                    v = co + ((x - sl) * 4 / s) ** 2
                    if v < nxt.get(sl, (9e9,))[0]: nxt[sl] = (v, pa + (sl,))
            front = nxt
        if front:
            co, pa = min(front.values())
            co += c + (.35 if pa and pa[0] else 0)
            if co < best[0]: best = (co, s, pa)
    return best


def barfit(E, a, b, nb, sub, free):
    """Place the beats inside a bar. Steady music keeps them even; rubato lets them breathe."""
    ts = [e["t"] for e in E if a - 1e-4 <= e["t"] < b - 1e-4]
    L, m, stiff = [a] + ts + [b], (b - a) / nb, 4 if free else 40
    c = {round(x + (y - x) * r, 3) for x, y in zip(L, L[1:]) for r in ((0,) if y - x < .3 else (0, .25, .5, .75))}
    c = sorted(c | {round(a, 3), round(b, 3)} | {round(a + k * m, 3) for k in range(nb)})
    S = {c[0]: (0, [])}
    for k in range(nb):
        M = {}
        for x, (co, pa) in S.items():
            for y in c:
                if (k == nb - 1 and y != c[-1]) or not .5 * m < y - x < 1.7 * m: continue
                f = fit([t for t in ts if x - 1e-3 <= t < y - 1e-3], x, y, sub)
                v = co + f[0] + stiff * math.log((y - x) / m) ** 2
                if v < M.get(y, (9e9,))[0]: M[y] = (v, pa + [(x, y, f[1], f[2])])
        S = M
    return S[c[-1]]


def build_events(N, cfg):
    """Chords, grace notes and rolls. A grace note is a single quick note leading into the next on the same string."""
    by, last = {n["id"]: n for n in N}, {}
    for i in list(cfg.get("grace", [])) + list(cfg.get("not_grace", [])): assert i in by, f"song.json grace: no note {i}"
    N = sorted(N, key=lambda n: (n["t"], n["p"]))
    E = []
    for i, n in enumerate(N):
        roll = next((r for r in cfg.get("rolls", []) if r[0] - .005 <= n["t"] <= r[1] + .005), None)
        near = E and n["t"] - E[-1]["t"] <= .045
        if E and all(m["s"] != n["s"] for m in E[-1]["n"]) and (near or (roll and E[-1]["roll"] == roll)): E[-1]["n"].append(n)
        else: E.append(dict(t=n["t"], n=[n], grace=[], roll=roll))
    # automatic rolls: three or more strings, bass to treble, in quick succession
    out = []
    for e in E:
        p = out[-1] if out else None
        if p and not cfg.get("no_auto_rolls") and len(e["n"]) == 1 and not e["roll"] and e["t"] - p["n"][-1]["t"] < .075 and all(m["s"] > e["n"][0]["s"] and m["p"] < e["n"][0]["p"] for m in p["n"]):
            p["n"].append(e["n"][0]); p["auto"] = True
        else: out.append(e)
    E = []
    for e in out:  # two strings are not a roll: undo
        if e.get("auto") and len(e["n"]) < 3: E += [dict(t=n["t"], n=[n], grace=[], roll=None) for n in e["n"]]
        else:
            if e.pop("auto", 0): e["roll"] = [e["n"][0]["t"], e["n"][-1]["t"]]
            E.append(e)
    yes, no, out, wait = set(cfg.get("grace", [])), set(cfg.get("not_grace", [])), [], []
    for e, nx in zip(E, E[1:] + [None]):
        n = e["n"][0]
        auto = nx and len(e["n"]) == 1 and nx["t"] - e["t"] < .085 and any(m["s"] == n["s"] and 0 < abs(m["f"] - n["f"]) <= 3 for m in nx["n"])
        if len(e["n"]) == 1 and n["id"] not in no and (n["id"] in yes or auto): wait.append(n); continue
        e["grace"], wait = wait, []
        out.append(e)
    assert not wait, "the last note cannot be a grace note"
    return out


def meter(s):
    a, b = map(int, s.split("/"))
    comp = b == 8 and a % 3 == 0 and a > 3
    return (a // 3 if comp else a), comp


def beats_hint(J, E, bpm, nb):
    import librosa
    from pathlib import Path
    from scipy.io import wavfile
    sr, x = wavfile.read(Path(J["work"]) / "audio.wav")
    env = librosa.onset.onset_strength(y=x.astype("f4") / 32768, sr=sr, hop_length=441)
    for e in E: env[max(0, int(e["t"] * 100) - 1):int(e["t"] * 100) + 2] += env.mean() * (1 + .5 * len(e["n"]))
    kw = dict(bpm=bpm) if bpm else {}
    tempo, b = librosa.beat.beat_track(onset_envelope=env, sr=sr, hop_length=441, units="time", trim=False, **kw)
    w = [sum(len(e["n"]) + 2 * (min(n["p"] for n in e["n"]) < 52) for e in E if abs(e["t"] - t) < .06) + env[min(len(env) - 1, int(t * 100))] / env.max() for t in b]
    ph = max(range(nb), key=lambda k: np.mean(w[k::nb]))
    print(f"beat {60 / np.median(np.diff(b)):.1f} per minute, spread {100 * np.std(np.diff(b)) / np.mean(np.diff(b)):.0f}% (over 8% suggests rubato or a wrong tempo; also consider half or double)")
    print("beats:", " ".join(f"{t:.2f}" for t in b))
    print("suggested downbeats:", json_list(b[ph::nb]))


def json_list(x):
    return "[" + ", ".join(f"{t:.2f}" for t in x) + "]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work"); ap.add_argument("--beats", action="store_true"); ap.add_argument("--bpm", type=float)
    a = ap.parse_args()
    cfg, N = load(a.work, "song.json", {"-": 0}), load(a.work, "fingers.json")
    E = build_events(N, cfg)
    if a.beats: return beats_hint({"work": a.work}, E, a.bpm, meter(cfg.get("time", "4/4"))[0])
    D = cfg.get("downbeats")
    assert D and len(D) > 1, "song.json needs 'downbeats': the time of each bar line, plus the end of the last bar. Try --beats for a suggestion."
    assert all(y - x > .3 for x, y in zip(D, D[1:])), "downbeats must rise"
    D = [min((e["t"] for e in E), key=lambda t: abs(t - d)) if min(abs(e["t"] - d) for e in E) < .09 else d for d in D]  # snap to what was played
    extra = [e for e in E if e["t"] >= D[-1] - .02]
    assert not extra, f"{len(extra)} events after the last downbeat ({extra[0]['t']}s): add bars or drop them"
    per, bars, base = cfg.get("meters", {}), [], cfg.get("time", "4/4")
    pk = [e for e in E if e["t"] < D[0] - .02]
    beat = np.median([(y - x) / meter(base)[0] for x, y in zip(D, D[1:])])
    if pk:
        k = max(1, math.ceil((D[0] - pk[0]["t"]) / beat - .15))
        assert k < 2 * meter(base)[0], f"notes start {D[0] - pk[0]['t']:.1f}s before the first downbeat: add earlier downbeats"
        D = [min(pk[0]["t"], D[0] - k * beat)] + D
    num = 0 if pk else 1
    for i, (x, y) in enumerate(zip(D, D[1:])):
        sig = per.get(str(i + num), base)
        nb, comp = meter(sig)
        if pk and i == 0: nb = k
        c, bt = barfit(E, x, y, nb, COMPOUND if comp else SIMPLE, cfg.get("rubato"))
        beats = [dict(t=round(u, 3), end=round(v, 3), sub=s, slots=list(p), ev=[e for e in E if u - 1e-3 <= e["t"] < v - 1e-3]) for u, v, s, p in bt]
        ov = cfg.get("rhythm", {}).get(str(i + num))
        if ov:  # "4:0,1,2,3 | 2:0,1 | 1:"
            ev, parts = [e for b in beats for e in b["ev"]], [q.strip().split(":") for q in ov.split("|")]
            sl = [[int(z) for z in q[1].split(",") if z.strip()] for q in parts]
            assert len(parts) == nb and sum(map(len, sl)) == len(ev), f"bar {i + num}: rhythm needs {nb} beats and {len(ev)} notes/chords in total"
            for b, q, z in zip(beats, parts, sl):
                assert z == sorted(set(z)) and all(0 <= v < int(q[0]) for v in z), f"bar {i + num}: bad slots {z}"
                b.update(sub=int(q[0]), slots=z, ev=ev[:len(z)]); ev = ev[len(z):]
            c = 0
        bars.append(dict(num=i + num, sig=sig, compound=comp, pickup=bool(pk and i == 0), fit=round(c, 1), beats=beats))
    seq = [e for b in bars for q in b["beats"] for e in q["ev"]]
    assert len(seq) == len(E), "internal: an event was lost"
    ids = {n["id"]: (e, n) for e in seq for n in e["n"] + e["grace"]}
    for t, sym in cfg.get("chords", []):
        root, q, bass = chord_parts(sym)
        assert q in CHORDS, f"chord {sym}: unknown type {q!r}. Known: {', '.join(k for k in CHORDS if k)}"
        e = min(seq, key=lambda e: abs(e["t"] - t))
        assert abs(e["t"] - t) < .2, f"chord {sym} at {t}: nothing is played there"
        assert "chord" not in e, f"two chords on the event at {e['t']}"
        e["chord"] = sym
    prev = {}
    for e in seq:
        for n in e["grace"] + e["n"]:
            n["prev"] = prev.get(n["s"]); prev[n["s"]] = dict(id=n["id"], f=n["f"], t=n["t"])
    for i, k in cfg.get("marks", {}).items():
        assert int(i) in ids, f"mark: no note {i}"
        n = ids[int(i)][1]; q = n["prev"]
        assert k in ("H", "P", "S", "V", "B1/2", "B1", "B2", "M", "N"), f"mark {i}: {k} is not one of H P S V B1/2 B1 B2 M N"
        if k in "HPS": assert q and q["f"] != n["f"], f"mark {i} ({n['name']} at {n['t']}): nothing before it on string {n['s']} to {k} from"
        if k in "HP": assert (k == "H") == (n["f"] > q["f"]), f"mark {i}: fret {q['f']} to {n['f']} cannot be {k}"
        n["mark"] = k
    for i in cfg.get("fermata", []): ids[i][0]["fermata"] = True
    for e, nx in zip(seq, seq[1:] + [None]):  # still ringing under the next attack?
        e["ring"] = bool(nx) and any(n["off"] - nx["t"] > .12 and all(m["s"] != n["s"] for m in nx["n"]) for n in e["n"])
    save(a.work, "score.json", dict(bars=bars, notes=len(ids)))
    CH = [e for e in seq if "chord" in e]
    for b in bars:
        flag = f"  <- unsure rhythm ({b['fit']})" if b["fit"] > (3.5 if b["compound"] else 2.5 * len(b["beats"]) / 4 + 1) else ""
        ev = [n for q in b["beats"] for e in q["ev"] for n in e["n"]]
        print(f"\nBar {b['num']}  {b['sig']}  {b['beats'][0]['t']:.2f}s  sounds like {guess(ev) if ev else '-'}{flag}")
        for j, q in enumerate(b["beats"]):
            print(f"  beat {j + 1} /{q['sub']}: " + ("; ".join(f"{s}) " + (f"[{e['chord']}] " if 'chord' in e else "") + ("roll " if e["roll"] else "") + "".join(f"(grace #{n['id']} {n['name']}) " for n in e["grace"]) +
                  " ".join(f"#{n['id']} {n['name']} {n['s']}/{n['f']}" for n in e["n"]) for s, e in zip(q["slots"], q["ev"])) or "-"))
    for e, nx in zip(CH, CH[1:] + [None]):
        part = [n for x in seq if e["t"] <= x["t"] < (nx["t"] if nx else 9e9) for n in x["n"]]
        r, q, bass = chord_parts(e["chord"])
        T = {(pc(r) + int(i)) % 12 for i in CHORDS[q].split()} | ({pc(bass)} if bass else set())
        P = {n["p"] % 12 for n in part}
        out = [NAMES[p] for p in sorted(P - T)]; miss = [NAMES[p] for p in sorted(T - P)]
        if len(out) > 1 or len(miss) > 1: print(f"check chord {e['chord']} at {e['t']}: also heard {out}, not heard {miss}")
    print(f"\n{len(bars)} bars, {len(ids)} notes")


if __name__ == "__main__":
    main()
