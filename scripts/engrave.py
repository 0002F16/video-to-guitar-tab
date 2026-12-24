#!/usr/bin/env python3
"""WORK/score.json + song.json -> a print-ready PDF.   engrave.py WORK OUT.pdf"""
import sys
from pathlib import Path
from reportlab.lib.pagesizes import A4, letter
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from common import STANDARD, load, tuning
from score import chord_parts, meter

FONTS = Path(__file__).resolve().parent.parent / "assets" / "fonts"
for k, f in dict(R="STIXTwoText-Regular", B="STIXTwoText-Bold", I="STIXTwoText-Italic", BI="STIXTwoText-BoldItalic", D="DejaVuSans-Digits", M="TabSymbols").items():
    pdfmetrics.registerFont(TTFont(k, str(FONTS / f"{f}.ttf")))
# Titles and names in other scripts (Korean, Japanese, ...) need a font from this computer; it gets embedded.
OTHER = ["/System/Library/Fonts/Supplemental/Arial Unicode.ttf", "/Library/Fonts/Arial Unicode.ttf", "C:/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/msyh.ttc",
         "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf", "/usr/share/fonts/truetype/unfonts-core/UnBatang.ttf", "/usr/share/fonts/truetype/fonts-japanese-mincho.ttf"]


def other_font(ch):
    for i, p in enumerate(OTHER):
        if not Path(p).exists(): continue
        if f"X{i}" not in pdfmetrics.getRegisteredFontNames(): pdfmetrics.registerFont(TTFont(f"X{i}", p))
        if ord(ch) in pdfmetrics.getFont(f"X{i}").face.charToGlyph: return f"X{i}"
    sys.exit(f"No font on this computer can show {ch!r}. Write that title or name in Latin letters.")


LS, FS, M = 7.2, 6.9, 42            # string spacing, fret digit size, page margin
STAFF, STEM = 5 * LS, 22
UNIT = 15.0                         # comfortable width of one beat-unit; systems are fitted around it
TUPLET = {3: "3", 5: "5", 6: "6", 7: "7"}
SLOT = {False: {1: 4, 2: 2, 4: 1, 8: .5, 3: 2, 6: 1, 5: 1, 7: 1}, True: {1: 6, 2: 3, 3: 2, 6: 1, 12: .5}}  # in sixteenths
PLAIN, DOTTED = {16: 5, 8: 4, 4: 0, 2: 1, 1: 2, .5: 3}, {12: 4, 6: 0, 3: 1, 1.5: 2, .75: 3}


class Tab:
    def __init__(s, work, out):
        s.cfg, s.score = load(work, "song.json"), load(work, "score.json")
        s.bars = s.score["bars"]
        s.W, s.H = {"a4": A4, "letter": letter}[s.cfg.get("paper", "letter").lower()]
        s.c = canvas.Canvas(str(out), pagesize=(s.W, s.H), initialFontName="R")
        s.title, s.sub = s.cfg.get("title", "Untitled"), s.cfg.get("subtitle", "")
        s.c.setTitle(s.title); s.c.setSubject("Guitar tablature"); s.c.setAuthor(s.cfg.get("credits", "")); s.c.setCreator("video-to-guitar-tab")
        s.drawn = s.marks = s.chords = 0
        s.page = 1
        s.xy, s.last = {}, None
        end = -1
        for i, b in enumerate(s.bars):
            b["items"], end = s.items(b, end)
            b["show_sig"] = not b["pickup"] and (i == 0 or s.bars[i - 1]["pickup"] or s.bars[i - 1]["sig"] != b["sig"])

    # ---- rhythm -------------------------------------------------------------------------------------------------
    def items(s, b, end):
        """A bar as a row of notes, ties and rests with written lengths."""
        out, comp = [], b["compound"]
        full = 6 if comp else 4
        for j, q in enumerate(b["beats"]):
            unit, n = SLOT[comp][q["sub"]], q["sub"]
            ev = dict(zip(q["slots"], q["ev"]))
            cuts = ([] if 0 in ev else [0]) + sorted(ev)
            for a, z in zip(cuts, cuts[1:] + [n]):
                silent = q["t"] + (q["end"] - q["t"]) * z / n - max(end, q["t"])
                kind = "note" if a in ev else "tie" if end > q["t"] + .15 or (silent < .22 and end > 0) else "rest"
                if a in ev: end = max([m["off"] for m in ev[a]["n"]] + [end if ev[a]["ring"] else -1])
                while a < z:
                    v = next(v for v in range(z - a, 0, -1) if v * unit in PLAIN or v * unit in DOTTED and v * unit != 12)
                    out.append(dict(beat=j, d=v * unit, kind=kind, ev=ev.get(a) if kind == "note" else None, tup=None if comp else TUPLET.get(n)))
                    a, kind = a + v, "tie" if kind == "note" else kind
        # a note held through following empty beats is written as one long note
        i = 0
        while i < len(out) - 1:
            a, z = out[i], out[i + 1]
            on_beat = a["d"] % full == 0
            if on_beat and z["d"] == full and z["kind"] == ("rest" if a["kind"] == "rest" else "tie") and a["beat"] != z["beat"] and (a["d"] + full in PLAIN or a["d"] + full in DOTTED) and not (a["kind"] == "rest" and a["beat"] % 2):
                a["d"] += full; out.pop(i + 1)
            else: i += 1
        if len(out) == 1 and out[0]["kind"] == "rest": out[0]["d"] = 16
        if b["pickup"] and out[0]["kind"] == "rest": out.pop(0)
        return out, end

    def widths(s, b):
        """Horizontal position of every item, in units, and the total width of the bar."""
        x, P = .8 + (1.35 if b["show_sig"] else 0), []
        for it in b["items"]:
            e = it["ev"]
            if e:
                if e["grace"]: x += .45 + sum(.68 if n["f"] > 9 else .56 for n in e["grace"])
                elif e["roll"]: x += .55
                if any(n.get("mark") == "S" for n in e["n"]): x += .35
            P.append(x)
            x += 1 + min(1.5, .18 * max(0, it["d"] - 1)) if e else .85
            if e and any(n["f"] > 9 for n in e["n"]): x += .12
            if e and "chord" in e: x += .06 * len(e["chord"])
            if e and any(n.get("mark", "").startswith("B") for n in e["n"]): x += .4
        return P, x + .3

    # ---- drawing helpers ------------------------------------------------------------------------------------------
    def text(s, x, y, t, font, size, align="left"):
        """Mixed text: music symbols and other scripts come from their own fonts."""
        known = pdfmetrics.getFont(font).face.charToGlyph
        if align != "left":
            w = sum(s.c.stringWidth(ch, font if ord(ch) in known else other_font(ch), size) for ch in t)
            x -= w if align == "right" else w / 2
        run = ""
        def flush():
            nonlocal x, run
            if run: s.c.setFont(font, size); s.c.drawString(x, y, run); x += s.c.stringWidth(run, font, size); run = ""
        for ch in t:
            if ch in "♭♯♮♩":
                flush(); z = size * (1.25 if ch == "♩" else .98)
                s.c.setFont("M", z); s.c.drawString(x + (.2 if ch != "♩" else 0), y, ch); x += s.c.stringWidth(ch, "M", z) * (.92 if ch != "♩" else 1)
            elif ord(ch) in known: run += ch
            else:
                flush(); f = other_font(ch)
                s.c.setFont(f, size * .94); s.c.drawString(x, y, ch); x += s.c.stringWidth(ch, f, size)
        flush()
        return x

    def chord_symbol(s, x, y, sym):
        paren = sym[0] == "(" and sym[-1] == ")"
        r, q, b = chord_parts(sym)
        nice = lambda t: t.replace("#", "♯").replace("b", "♭")
        if paren: x = s.text(x, y, "(", "R", 11)
        x = s.text(x, y, nice(r), "B", 11.5)
        if q.startswith("m") and not q.startswith("maj"): x = s.text(x, y, "m", "B", 10.5); q = q[1:]
        if q: x = s.text(x + .4, y + 3.2, q.replace("b", "♭").replace("#", "♯"), "B", 7.8)
        if b: x = s.text(x, y, "/" + nice(b), "B", 10.5)
        return s.text(x, y, ")", "R", 11) if paren else x

    def digit(s, n, x, y, size):
        c, t = s.c, f"‹{n['f']}›" if n.get("mark") == "N" else str(n["f"])
        w = c.stringWidth(t, "D", size)
        c.setFillGray(1); c.rect(x - w / 2 - .8, y - size * .4, w + 1.6, size * .8, stroke=0, fill=1)
        c.setFillGray(0); c.setFont("D", size); c.drawCentredString(x, y - size * .365, t)
        s.xy[n["id"]] = (x, y, w / 2, s.sysno); s.drawn += 1

    def wave(s, x, y, n, step, amp, up=False):
        p = s.c.beginPath(); p.moveTo(x, y); k = 1
        for _ in range(n):
            if up: p.curveTo(x + amp * k, y + step / 3, x + amp * k, y + 2 * step / 3, x, y + step); y += step
            else: p.curveTo(x + step / 3, y + amp * k, x + 2 * step / 3, y + amp * k, x + step, y); x += step
            k = -k
        s.c.drawPath(p)
        return x, y

    def rest(s, x, top, d):
        c, y = s.c, top - 2.5 * LS
        c.setFillGray(1); c.rect(x - 5, y - 9, 10, 18, stroke=0, fill=1); c.setFillGray(0)
        c.setStrokeGray(.35); c.setLineWidth(.4)
        for k in (2, 3): c.line(x - 5, top - k * LS, x + 5, top - k * LS)
        c.setStrokeGray(0)
        dot, core = d in DOTTED, PLAIN[d] if d in PLAIN else DOTTED[d]
        if core >= 4:
            yy = top - 2 * LS - 3.2 if core == 5 else top - 3 * LS
            c.rect(x - 4.5, yy, 9, 3.2, stroke=0, fill=1)
        elif core == 0:  # quarter
            c.setLineCap(1); p = c.beginPath(); p.moveTo(x - 1.8, y + 8.5); p.lineTo(x + 2, y + 3.8); c.setLineWidth(.9); c.drawPath(p)
            p = c.beginPath(); p.moveTo(x + 2, y + 3.8); p.curveTo(x - 1.6, y + 1, x - 1.2, y + .2, x + 2.4, y - 3.4); c.setLineWidth(2); c.drawPath(p)
            p = c.beginPath(); p.moveTo(x + 2.4, y - 3.4); p.curveTo(x - 2.6, y - 1.6, x - 3, y - 5, x + .4, y - 8); c.setLineWidth(1); c.drawPath(p); c.setLineCap(0)
        else:
            c.setLineWidth(.9); top_y = y + 1.5 + 2.2 * core
            c.line(x + 2.6, top_y, x - .6, y - 7)
            for k in range(core):
                yy = top_y - 4.6 * k; xx = x + 2.6 - 4.6 * k * .37
                c.circle(xx - 4.6, yy - .4, 1.25, stroke=0, fill=1); c.bezier(xx - 4.6, yy - 1.4, xx - 3, yy - 2.6, xx - 1.4, yy - 1.8, xx, yy)
        if dot: c.circle(x + 5, y + .5, .9, stroke=0, fill=1)

    def tie(s, a, b, y):
        s.c.setLineWidth(.6); s.c.bezier(a, y, a + 3, y - 3.4, b - 3, y - 3.4, b, y)

    # ---- one system -------------------------------------------------------------------------------------------------
    def rhythm(s, b, X, top, comp):
        c, y0, y1, info = s.c, top - STAFF - 5, top - STAFF - STEM, []
        for it, x in zip(b["items"], X):
            d = it["d"]; dot = d in DOTTED; core = DOTTED[d] if dot else PLAIN[d]
            if it["kind"] == "rest": s.rest(x, top, d); info.append((it, x, -1)); s.last = None; continue
            c.setLineWidth(.8)
            if core < 4: c.line(x, y0, x, y1)
            elif core == 4: c.line(x, y1 + 8.5, x, y1)
            if dot: c.circle(x + 3, y1 + (5 if core >= 3 else 8.8), .85, stroke=0, fill=1)
            if it["kind"] == "tie": s.tie(s.last + 2 if s.last is not None and s.last < x else x - 13, x - 2, y0 + 1)
            s.last = x; info.append((it, x, core if core < 4 else 0))
        for j in sorted({i["beat"] for i, *_ in info}):
            G = [g for g in info if g[0]["beat"] == j]
            for lv in (1, 2, 3):
                i, y = 0, y1 + (lv - 1) * 3.2
                while i < len(G):
                    if G[i][2] < lv: i += 1; continue
                    k = i
                    while k + 1 < len(G) and G[k + 1][2] >= lv: k += 1
                    if k > i: a, z = G[i][1], G[k][1]
                    elif i and G[i - 1][2] >= 1: a, z = G[i][1] - 5, G[i][1]
                    else: a, z = G[i][1], G[i][1] + 5
                    c.rect(a - .4, y, z - a + .8, 1.9, stroke=0, fill=1); i = k + 1
            t = G[0][0]["tup"]
            if t:
                a, z, m = G[0][1], G[-1][1], (G[0][1] + G[-1][1]) / 2
                c.setFont("BI", 8); c.drawCentredString(m, y1 - 8.6, t)
                if any(g[2] < 1 for g in G) and z > a:  # not one beam: show where the tuplet starts and ends
                    c.setLineWidth(.5)
                    for u, v in ((a, m - 4), (z, m + 4)): c.line(u, y1 - 6, v, y1 - 6); c.line(u, y1 - 6, u, y1 - 3.5)

    def mark(s, n):
        c, k = s.c, n["mark"]
        x, y, hw, sysno = s.xy[n["id"]]
        s.marks += 1
        if k in "HPS":
            q = s.xy.get(n["prev"]["id"])
            if not q or q[3] != sysno: q = (max(M + 18, x - 16), y, 0, sysno)
            a, h = q[0], min(5, 2.4 + (x - q[0]) * .07)
            c.setLineWidth(.75)
            if k == "S":
                d = 2.2 if n["f"] > n["prev"]["f"] else -2.2
                c.line(a + q[2] + 1.2, y - d, x - hw - 1.2, y + d); lx, ly, t = (a + q[2] + x - hw) / 2, y + 3, "sl."
            else: c.bezier(a, y + 3.4, a + (x - a) * .25, y + 3.4 + h, a + (x - a) * .75, y + 3.4 + h, x, y + 3.4); lx, ly, t = (a + x) / 2, y + 3.6 + h * .8, k
            w = c.stringWidth(t, "BI", 6.3)
            if n["s"] > 1: c.setFillGray(1); c.rect(lx - w / 2 - .3, ly - .3, w + .6, 4.6, stroke=0, fill=1); c.setFillGray(0)
            c.setFont("BI", 6.3); c.drawCentredString(lx, ly, t)
        elif k[0] == "B":
            c.setLineWidth(.75); x += hw + 1; z = max(y + 9, s.top + 5)
            c.bezier(x, y, x + 6, y, x + 7, y + 3, x + 7, z); p = c.beginPath(); p.moveTo(x + 5.2, z - 1); p.lineTo(x + 8.8, z - 1); p.lineTo(x + 7, z + 3); p.close(); c.drawPath(p, stroke=0, fill=1)
            c.setFont("BI", 6.8); c.drawCentredString(x + 7, z + 4.2, {"B1/2": "½", "B1": "full", "B2": "2"}[k])
        elif k == "V": c.setLineWidth(.8); s.wave(x - 6, max(y + 5, s.top + 4), 5, 2.6, 1.9)
        elif k == "M": c.setFont("BI", 6.3); c.drawCentredString(x, s.top + 3.5, "P.M.")

    def lines(s, top):
        c = s.c
        c.setLineWidth(.4); c.setStrokeGray(.35)
        for k in range(6): c.line(M, top - k * LS, s.x1, top - k * LS)
        c.setStrokeGray(0); c.setLineWidth(.8); c.line(M, top, M, top - STAFF)
        for k, ch in enumerate("TAB"): c.setFont("B", 11); c.drawCentredString(M + 7.5, top - LS * (k * 1.55 + 1.5), ch)

    def system(s, row, top, full=True):
        c, cfg = s.c, s.cfg
        s.sysno, s.top, s.last = id(row), top, None
        wide = [s.widths(b) for b in row]
        x0, total = M + 16, sum(w for _, w in wide)
        s.x1 = s.W - M if full else min(s.W - M, x0 + total * UNIT * 1.25)
        u, x, evs, cx = (s.x1 - x0) / total, x0, [], -99
        s.lines(top)
        lab = lambda b: [cfg.get(k, {}).get(str(b["num"])) for k in ("sections", "text")]
        up = top + (33 if any(any(lab(b)) for b in row) else 24)
        if row[0]["num"] > 1: c.setFont("I", 7.5); c.drawString(M, top + 4.5, str(row[0]["num"]))
        for b, (P, w) in zip(row, wide):
            sec, txt = lab(b)
            rx = x if x > x0 else M
            if sec:
                q = c.stringWidth(sec, "B", 11); c.setLineWidth(.8); c.rect(rx + .4, up - 3.4, q + 8, 13.4); c.setFont("B", 11); c.drawString(rx + 4.4, up, sec); rx += q + 15
            if txt: s.text(rx, up, txt, "BI", 10.5)
            if b["show_sig"]:
                X = x + .95 * u
                for v, yy in zip(b["sig"].split("/"), (2.05, 4.55)):
                    c.setFont("B", 19); sw = c.stringWidth(v, "B", 19)
                    c.setFillGray(1); c.rect(X - sw / 2 - 1, top - LS * yy - .6, sw + 2, 13.6, stroke=0, fill=1); c.setFillGray(0); c.drawCentredString(X, top - LS * yy, v)
            X = [x + p * u for p in P]
            for it, ex in zip(b["items"], X):
                e = it["ev"]
                if not e: continue
                gx = ex - 7.5
                for n in e["grace"][::-1]: s.digit(n, gx - (2 if n["f"] > 9 else 0), top - (n["s"] - 1) * LS, 5.2); gx -= 9.5 if n["f"] > 9 else 7.8
                for n in e["n"]: s.digit(n, ex, top - (n["s"] - 1) * LS, FS)
                if e["roll"]:
                    ys = [top - (n["s"] - 1) * LS for n in e["n"]]; c.setLineWidth(.7); xx = ex - 8
                    _, y = s.wave(xx, min(ys) - 3, max(2, round((max(ys) - min(ys) + 6) / 3)), 3, 1.8, up=True)
                    c.line(xx - 1.8, y - 2.2, xx, y + 1); c.line(xx + 1.8, y - 2.2, xx, y + 1)
                high = top + 5
                if any(n.get("mark", "")[:1] in ("B", "V", "M") for n in e["n"] + e["grace"]): high += 11
                if e.get("fermata"): c.setLineWidth(.9); c.arc(ex - 5, high - 2, ex + 5, high + 8, 0, 180); c.circle(ex, high + 4.4, .9, stroke=0, fill=1); high += 10
                if "chord" in e:
                    cx = s.chord_symbol(max(ex - 4, cx + 5), max(top + 13, high + 1), e["chord"]); s.chords += 1
                evs.append((ex, e))
            s.rhythm(b, X, top, b["compound"])
            x += w * u
            c.setLineWidth(.8); c.line(x, top, x, top - STAFF)
            if b is s.bars[-1]: c.setLineWidth(3); c.line(x - 1.5, top, x - 1.5, top - STAFF); c.setLineWidth(.8); c.line(x - 5, top, x - 5, top - STAFF)
        for _, e in evs:
            for n in e["grace"] + e["n"]:
                if "mark" in n and n["mark"] != "N": s.mark(n)
                elif "mark" in n: s.marks += 1
        s.ring(evs, top - STAFF - 38)

    def ring(s, evs, y):
        c, run, gap = s.c, [], 0
        def flush():
            if len(run) < 4: return
            a, z = run[0] - 3, run[-1] + 3
            c.setFont("I", 7.8); c.drawString(a, y, "let ring"); q = a + c.stringWidth("let ring", "I", 7.8) + 3
            c.setLineWidth(.5); c.setDash(3, 2.4); c.line(q, y + 2.2, z, y + 2.2); c.setDash(); c.line(z, y + 2.2, z, y + 5.5)
        for x, e in evs:
            if e["ring"]: run.append(x); gap = 0
            elif run:
                gap += 1
                if gap == 1: run.append(x)
                else: flush(); run = []
        flush()

    # ---- pages -------------------------------------------------------------------------------------------------------
    def rows(s):
        """Break into systems so that all are about equally dense."""
        room, w = (s.W - 2 * M - 16) / UNIT, [s.widths(b)[1] for b in s.bars]
        best = [(0, 0)] + [None] * len(w)
        for j in range(1, len(w) + 1):
            for i in range(max(0, j - 6), j):
                f = sum(w[i:j]) / room
                if f > 1.3 and j - i > 1: continue
                last = j == len(w)
                v = best[i][0] + (0 if last and f < 1 else (f - 1) ** 2 * (4 if f > 1 else 1)) + (.15 if last and j - i == 1 and f < .6 else 0) + .02
                if best[j] is None or v < best[j][0]: best[j] = (v, i)
        out, j = [], len(w)
        while j: i = best[j][1]; out.append((s.bars[i:j], sum(w[i:j]) / room)); j = i
        return out[::-1]

    def foot(s):
        s.c.setFont("R", 8.5); s.c.drawCentredString(s.W / 2, 24, str(s.page))

    def run(s):
        c, W, H, cfg = s.c, s.W, s.H, s.cfg
        open_ = tuning(cfg)
        for n in (n for b in s.bars for q in b["beats"] for e in q["ev"] for n in e["n"] + e["grace"]):
            if open_[6 - n["s"]] + n["f"] != n["p"]:
                sys.exit(f"note {n['id']}: string {n['s']} fret {n['f']}, counted from the capo, is not {n['name']}. If tuning or capo changed, rerun fingers.py and score.py.")
        size = 25
        while c.stringWidth(s.title, "B", size) > W - 2 * M: size -= 1
        s.text(W / 2, H - 52, s.title, "B", size, "center"); s.text(W / 2, H - 69, s.sub, "I", 11.5, "center")
        t = cfg.get("tuning", STANDARD)
        info = ("Standard tuning" if t == STANDARD else "Tuning, low to high: " + " ".join(str(x).rstrip("0123456789") for x in t)) + (f", capo on fret {cfg['capo']} (tab numbers count from the capo)" if cfg.get("capo") else "")
        s.text(M, H - 88, info.replace("#", "♯").replace("b", "♭") if t != STANDARD else info, "R", 9.5)
        s.text(W - M, H - 88, cfg.get("credits", ""), "R", 9.5, "right")
        first = next(b for b in s.bars if not b["pickup"])
        if "tempo" in cfg or not cfg.get("rubato"):
            nb, comp = meter(first["sig"])
            real = [b for b in s.bars if not b["pickup"]]
            bpm = 60 * sum(len(b["beats"]) for b in real) / (real[-1]["beats"][-1]["end"] - real[0]["beats"][0]["t"])
            key = str(s.bars[0]["num"])
            tx = cfg.setdefault("text", {})
            tx[key] = cfg.get("tempo", f"♩{'.' if comp else ''} = {bpm:.0f}") + ("   " + tx[key] if key in tx else "")
        rows, plan, page, y = s.rows(), [], [], H - 104
        for row, f in rows:
            tall = 48 if any(str(b["num"]) in cfg.get(k, {}) for b in row for k in ("sections", "text")) else 33
            need = tall + STAFF + 50
            if y - need < 34: plan.append((page, y)); page, y = [], H - 50
            page.append((row, f, tall, need)); y -= need
        plan.append((page, y))
        for i, (page, left) in enumerate(plan):
            if i: s.foot(); c.showPage(); s.page += 1; s.text(M, H - 32, s.title, "I", 9); s.text(W - M, H - 32, s.sub, "I", 9, "right"); c.setLineWidth(.4); c.line(M, H - 37, W - M, H - 37)
            pad = min(14, (left - 34) / max(1, len(page))) if i < len(plan) - 1 or len(page) > 4 else 6
            y = H - (50 if i else 104)
            for row, f, tall, need in page: s.system(row, y - tall, full=f > .72 or row[-1] is not s.bars[-1]); y -= need + pad
        s.foot(); c.save()
        want = sum("mark" in n for b in s.bars for q in b["beats"] for e in q["ev"] for n in e["n"] + e["grace"])
        assert s.drawn == s.score["notes"], f"drew {s.drawn} of {s.score['notes']} notes"
        assert s.marks == want and s.chords == sum("chord" in e for b in s.bars for q in b["beats"] for e in q["ev"])
        print(f"{s.drawn} notes, {s.chords} chords, {s.marks} marks, {len(s.bars)} bars, {s.page} pages")


if __name__ == "__main__":
    if len(sys.argv) != 3: sys.exit(__doc__)
    Tab(sys.argv[1], sys.argv[2]).run()
