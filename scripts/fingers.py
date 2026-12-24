#!/usr/bin/env python3
"""Choose string and fret for every note: WORK/notes.json (+ hand.npz, song.json) -> WORK/fingers.json.
Uses the filmed left hand when neck.py has run, otherwise the easiest playable fingering.
Also draws WORK/review*.jpg so the choices can be checked against the picture.
  fingers.py WORK                 place all notes
  fingers.py WORK --frames 12 15  picture strip of seconds 12 to 15"""
import itertools, sys
from pathlib import Path
import cv2
import numpy as np
from common import load, midi, name, save, tuning
from neck import BOT, NUT, TOP, grid, string_y, wire

MAXF = 22


def edited(work, cfg):
    """Detected notes after the corrections in song.json."""
    J = load(work, "notes.json")
    drop, keep = set(cfg.get("drop", [])), set(cfg.get("keep", []))
    unknown = (drop | keep) - {n["id"] for n in J["notes"]}
    assert not unknown, f"song.json drop/keep: no such note id {sorted(unknown)}"
    N = [n for n in J["notes"] if n["id"] not in drop and ("ghost" not in n or n["id"] in keep)]
    for i, a in enumerate(cfg.get("add", [])):
        p = midi(a["p"])
        N.append(dict(id=10000 + i, t=a["t"], off=a.get("off", a["t"] + .5), p=p, name=name(p), conf=1., noise=[0, 0], rise=0))
    return sorted(N, key=lambda n: (n["t"], n["p"]))


def groups(N, gap=.045):
    g = []
    for n in N:
        if g and n["t"] - g[-1][0]["t"] <= gap and all(m["p"] != n["p"] for m in g[-1]): g[-1].append(n)
        else: g.append([n])
    return g


class Hand:
    def __init__(s, work):
        d = np.load(Path(work) / "hand.npz")
        s.t, s.ref, s.bg, s.data = d["t"], d["ref"], d["bg"].astype(int), d["data"]
        s.end, s.shift, s.memo = np.cumsum(d["size"]), 0., {}
        # Learn the hand's own colour from pixels that differ from the empty fretboard: works for any skin or wood.
        fg, bg = np.zeros((32, 32)), np.zeros((32, 32))
        for i in np.linspace(0, len(s.t) - 1, min(len(s.t), 160)).astype(int):
            im = s.image(i)
            m = s.diff(im, i)[TOP + 6:BOT + 4, 60:NUT - 10] > 60
            c = cv2.cvtColor(im, cv2.COLOR_BGR2YCrCb)[TOP + 6:BOT + 4, 60:NUT - 10, 1:] // 8
            np.add.at(fg, (c[m][:, 0], c[m][:, 1]), 1); np.add.at(bg, (c[~m][:, 0], c[~m][:, 1]), 1)
        fg, bg = (cv2.GaussianBlur(x / max(1, x.sum()), (0, 0), .8) for x in (fg, bg))
        s.like = np.log((fg + 1e-4) / (bg + 1e-4))

    def image(s, i):
        return cv2.imdecode(s.data[s.end[i - 1] if i else 0:s.end[i]], 1)

    def diff(s, im, i):
        return abs(cv2.GaussianBlur(im, (5, 5), 0).astype(int) - s.bg[s.ref[i]]).sum(2)

    def mask(s, im, i):
        c = cv2.cvtColor(cv2.GaussianBlur(im, (5, 5), 0), cv2.COLOR_BGR2YCrCb)[..., 1:] // 8
        m = (s.like[c[..., 0], c[..., 1]] + np.clip((s.diff(im, i) - 45) / 25, -2, 2)) > .7
        m = cv2.morphologyEx(m.astype("u1"), cv2.MORPH_OPEN, np.ones((7, 7), "u1"))
        # On pale necks fingers break into pieces: join them, keep only shapes reaching in from the hand's side.
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 23), "u1"))
        band = m[TOP - 12:BOT + 9]
        _, lab, st, _ = cv2.connectedComponentsWithStats(band)
        good = [k for k in range(1, len(st)) if st[k][1] + st[k][3] >= BOT - TOP + 6 and st[k][4] > 250]
        m[TOP - 12:BOT + 9] = np.isin(lab, good)
        return m

    def near(s, t):
        t += s.shift
        return [int(i) for i in np.where((s.t > t - .02) & (s.t < t + .12))[0]]

    def sync(s, g, open_, capo):
        """Many clips have sound and picture out of step. Find the shift at which the hand best matches the notes."""
        some = [g[i] for i in np.linspace(0, len(g) - 1, min(len(g), 130)).astype(int)]
        def misfit(d):
            s.shift, v = d, []
            for k in some:
                c = s.cost(k[0]["t"])
                if c is None: continue
                for n in k:
                    o = [c[q, n["p"] - open_[q] + capo] for q in range(6) if 0 < n["p"] - open_[q] <= MAXF - capo]
                    if o and n["conf"] > .4: v.append(min(1.5, *o))
            return np.mean(v) if v else 9.
        D = np.arange(-12, 13) * .05
        m = np.array([misfit(d) for d in D])
        i = int(m.argmin())
        # Songs repeat, so a shallow dip means nothing. Trust it only when it stands clear of the curve's own jitter.
        jitter = np.std(np.diff(m)) / 2 ** .5 + 1e-6
        s.shift = float(D[i]) if m[12] - m[i] > 5 * jitter else 0.
        clear = np.median(m) - m[i] > 4 * jitter
        return s.shift, clear

    def on_neck(s, t):
        # enough columns where the shape covers at least two strings; sleeves only touch the edge
        a = [(s.mask(s.image(i), i)[TOP + 4:BOT, 60:NUT - 10].sum(0) > 16).sum() for i in s.near(t)]
        return not a or max(a) > 60

    def cost(s, t):
        """Cost of a finger on each string/fret: low when a fingertip ends just past that string in that fret."""
        out = []
        for i in s.near(t):
            if i in s.memo: out.append(s.memo[i]); continue
            m, C = s.mask(s.image(i), i), np.full((6, MAXF + 1), 3.)
            for f in range(1, MAXF + 1):
                a, w = wire(f), wire(f - 1) - wire(f)
                tops = []
                for x in range(max(0, int(a - .25 * w)), int(a + .85 * w), 2):
                    y = np.where(m[TOP - 12:BOT + 9, x])[0]
                    if len(y) > 6: tops.append(y[0] + TOP - 12)
                if len(tops) < 3: continue
                tip = np.sort(tops)[1]
                for k in range(6):
                    d = string_y(k) - tip  # > 0: the finger reaches past this string
                    C[k, f] = (min(3, abs(d + 1) / 9) if d < 4 else min(1.3, .3 + d / 30)) if d >= -9 else 3
            out.append(C); s.memo[i] = C
        return np.mean(out, 0) if out else None


def solve(g, open_, capo, hand, fixed):
    C, cand, lost = [hand.cost(k[0]["t"]) if hand else None for k in g], [], []
    for k, c in zip(g, C):
        while True:
            opts = []
            for n in k:
                o = []
                for s in range(6):
                    f = n["p"] - open_[s]
                    if not 0 <= f <= MAXF - capo: continue
                    if n["id"] in fixed and fixed[n["id"]] != (s, f): continue
                    # sight: the picture decides; no sight: prefer low frets, slightly prefer open strings
                    v = 0 if n["id"] in fixed else (1.5 if f == 0 else c[s, f + capo]) if c is not None else .06 * f
                    o.append((s, f, float(v)))
                opts.append(o)
            L = []
            for a in itertools.product(*opts):
                if len({x[0] for x in a}) < len(a): continue
                fr = [x[1] for x in a if x[1]]
                span = max(fr) - min(fr) if fr else 0
                L.append((a, sum(x[2] for x in a) + .5 * max(0, span - 3) + (.15 * max(0, len(set(fr)) - 4)), np.mean(fr) if fr else None))
            if L: break
            bad = min(k, key=lambda n: (n["id"] in fixed, n["conf"]))  # physically impossible together
            assert bad["id"] not in fixed, f"note {bad['id']} ({bad['name']}): the fix in song.json is not possible there"
            k.remove(bad); lost.append(bad)
        cand.append(sorted(L, key=lambda x: x[1])[:14])
    weight = [.12 if c is not None else .6 for c in C]

    def move(i, a, j, b):
        v = 0
        for x, (s, f, _) in zip(g[i], a[0]):
            for y, (s2, f2, _) in zip(g[j], b[0]):
                if s == s2 and x["p"] != y["p"] and x["off"] - y["t"] > .09: v += 1.2  # one string cannot ring twice
        if j == i + 1 and a[2] is not None and b[2] is not None: v += weight[j] * max(0, abs(a[2] - b[2]) - 2)
        return v

    S, back = {(-1, b): x[1] for b, x in enumerate(cand[0])}, []
    for i in range(1, len(g)):
        N, B = {}, {}
        step = [[move(i - 1, p, i, q) for q in cand[i]] for p in cand[i - 1]]
        skip = [[move(i - 2, p, i, q) for q in cand[i]] for p in cand[i - 2]] if i > 1 else None
        for (a, b), v in S.items():
            for d, q in enumerate(cand[i]):
                u = v + q[1] + step[b][d] + (skip[a][d] if a >= 0 else 0)
                if u < N.get((b, d), 1e9): N[b, d], B[b, d] = u, (a, b)
        S = N; back.append(B)
    k = min(S, key=S.get)
    path = [k[1]]
    for B in back[::-1]: k = B[k]; path.append(k[1])
    return [cand[i][p][0] for i, p in enumerate(path[::-1])], C, lost


def strip(hand, i, text, notes=(), capo=0):
    im = grid(cv2.convertScaleAbs(hand.image(i), alpha=1.35, beta=10))
    for n in notes:
        f = n["f"] + capo
        x = int((wire(f) + wire(f - 1)) / 2) if n["f"] else NUT + 10
        cv2.circle(im, (x, int(string_y(6 - n["s"]))), 5, (0, 255, 0) if n["cost"] < .9 else (255, 60, 255), 1, cv2.LINE_AA)
    im = im[24:BOT + 24]
    im[-18:] = 0
    cv2.putText(im, text, (6, len(im) - 4), 0, .52, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def pages(work, stem, P, rows=20):
    for old in Path(work).glob(f"{stem}*.jpg"): old.unlink()
    for i in range(0, len(P), rows): cv2.imwrite(str(Path(work) / f"{stem}{i // rows:02d}.jpg"), np.vstack(P[i:i + rows]))
    print(f"{stem}00.jpg to {stem}{(len(P) - 1) // rows:02d}.jpg written")


def sheets(work, g, hand, capo):
    P = []
    for k in g:
        ix = hand.near(k[0]["t"]) or [int(abs(hand.t - k[0]["t"] - hand.shift).argmin())]
        P.append(strip(hand, ix[-1], f"{k[0]['t']:.2f}s  " + "   ".join(f"#{n['id']} {n['name']} {n['s']}/{n['f']}" for n in k), k, capo))
    pages(work, "review", P)


def frames(work, a, b):
    """Picture strip of a passage, with the notes heard at each moment: shows if sound and picture are in step."""
    hand, N = Hand(work), load(work, "notes.json")["notes"]
    pages(work, "frames", [strip(hand, int(abs(hand.t - t).argmin()), f"picture {t:.2f}s   heard: " + " ".join(n["name"] for n in N if abs(n["t"] - t) <= .05 and "ghost" not in n)) for t in np.arange(a, b, .1)])


def main(work):
    cfg = load(work, "song.json", {})
    open_, capo = tuning(cfg), int(cfg.get("capo", 0))
    N = edited(work, cfg)
    low = [n for n in N if n["p"] < min(open_)]
    if low: print(f"{len(low)} notes are below the lowest open string (first: {low[0]['name']} at {low[0]['t']}s). Is the tuning or capo right? They are left out.")
    N = [n for n in N if min(open_) <= n["p"] <= max(open_) + MAXF - capo]
    if not N: sys.exit("No playable notes.")
    fixed = {}
    for i, sf in cfg.get("fix", {}).items():
        s, f = map(int, sf.split("/"))
        n = next((n for n in N if n["id"] == int(i)), None)
        assert n, f"song.json fix: no note {i}"
        assert 1 <= s <= 6 and open_[6 - s] + f == n["p"], f"song.json fix {i}: {sf} is not {n['name']} in this tuning"
        fixed[int(i)] = (6 - s, f)
    hand = Hand(work) if (Path(work) / "hand.npz").exists() else None
    g = groups(N)
    if hand:
        d, clear = hand.sync(g, open_, capo) if "sync" not in cfg else (cfg["sync"], True)
        hand.shift = d
        if clear: print("picture in step with the sound" if abs(d) < .04 else f"picture is {abs(d):.2f}s {'behind' if d > 0 else 'ahead of'} the sound; corrected")
        else: print("could not tell whether picture and sound are in step: compare a hand move with its chord in the review sheets, and set \"sync\" in song.json if needed")
    A, C, lost = solve(g, open_, capo, hand, fixed)
    for k, a, c in zip(g, A, C):
        for n, (s, f, v) in zip(k, a): n.update(s=6 - s, f=f, cost=round(v, 2), seen=c is not None)
    out = [n for k in g for n in k]
    save(work, "fingers.json", out)
    if hand: sheets(work, g, hand, capo)
    weak = [n for n in out if n["seen"] and n["cost"] >= .9 and n["f"]]
    print(f"{len(out)} notes placed" + (f", {len(weak)} not confirmed by the picture: " + ", ".join(f"#{n['id']}" for n in weak[:60]) + (" ..." if len(weak) > 60 else "") if hand else " from sound alone (no view of the neck)"))
    if hand:
        off = [k[0] for k in g if not hand.on_neck(k[0]["t"])]
        if off: print("no hand on the neck, so probably open strings or not this guitar: " + ", ".join(f"#{n['id']} {n['t']:.2f}s" for n in off))
    for n in lost: print(f"left out, cannot be played with its neighbours: #{n['id']} {n['name']} at {n['t']}s")


if __name__ == "__main__":
    if len(sys.argv) == 2: main(sys.argv[1])
    elif len(sys.argv) == 5 and sys.argv[2] == "--frames": frames(sys.argv[1], float(sys.argv[3]), float(sys.argv[4]))
    else: sys.exit(__doc__)
