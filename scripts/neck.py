#!/usr/bin/env python3
"""Find the fretboard in the video and flatten it at every note.
  neck.py shots WORK    list camera shots, save one full frame per shot to mark
  neck.py mark WORK     check and correct the corners in WORK/neck.json, draw mark.jpg
  neck.py track WORK    follow the neck through the whole video, save hand.npz and grid.jpg"""
import multiprocessing as mp, os, sys
from pathlib import Path
import cv2
import numpy as np
from common import load, save

W, H, TOP, BOT, NUT = 1500, 150, 60, 116, 1475   # flat view: bass string on top, nut on the right
LEN = 2030                                        # nut to bridge in flat pixels
MID = (TOP + BOT) / 2
wire = lambda n: NUT - LEN * (1 - 2 ** (-n / 12))


def string_y(s):  # s: 0 = low E ... 5 = high E
    return TOP + (BOT - TOP) * (.08 + .168 * s)


def cap(work):
    c = cv2.VideoCapture(load(work, "notes.json")["media"])
    if not c.isOpened() or not c.get(cv2.CAP_PROP_FRAME_COUNT):
        sys.exit("No readable video in this file. Skip the neck steps; fingers.py also works from sound alone.")
    return c


def read_at(c, times):
    """Decode forward once; seeking is unreliable in many files."""
    fps, i = c.get(cv2.CAP_PROP_FPS) or 25, 0
    start = max(0, int(times[0] * fps) - 1)
    if start > 5 * fps:
        c.set(cv2.CAP_PROP_POS_FRAMES, start)
        i = int(c.get(cv2.CAP_PROP_POS_FRAMES))
    im = None
    for t in times:
        want = int(round(t * fps))
        while i <= want:
            if not c.grab(): return
            i += 1
            im = None
        if im is None:
            ok, im = c.retrieve()
            if not ok: return
        yield t, im


def shots(work):
    dur, prev, cuts = load(work, "notes.json")["duration"], None, [0.0]
    for t, im in read_at(cap(work), np.arange(0, dur, .25)):
        g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (160, 90)).astype(int)
        if prev is not None and abs(g - prev).mean() > 14: cuts.append(float(t))
        prev = g
    cuts = [a for a, b in zip(cuts, cuts[1:] + [dur]) if b - a > .6]
    mids = [(a + b) / 2 for a, b in zip(cuts, cuts[1:] + [dur])]
    tiles = []
    for i, (t, im) in enumerate(read_at(cap(work), mids)):
        cv2.imwrite(str(Path(work) / f"shot{i}.png"), im)
        s = cv2.resize(im, (640, int(640 * im.shape[0] / im.shape[1])))
        cv2.putText(s, f"shot{i}  t={t:.2f}", (8, 26), 0, .8, (0, 255, 255), 2)
        tiles.append(s)
        print(f"shot{i}: from {cuts[i]:.2f}s, saved frame t={t:.3f}, size {im.shape[1]}x{im.shape[0]}")
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 3)
    cv2.imwrite(str(Path(work) / "shots.jpg"), np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))


def corners(r):
    x = wire(r["end_fret"])
    return np.float32([r["nut_bass"], r["nut_treble"], r["end_treble"], r["end_bass"]]), np.float32([(NUT, TOP), (NUT, BOT), (x, BOT), (x, TOP)])


sift = None


def feats(im, quad=None, loose=0.):
    """Tracking points. With quad, only the guitar around the neck: the background moves differently."""
    global sift
    sift = sift or cv2.SIFT_create(1500)
    g, x0, y0, m = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), 0, 0, None
    s = min(1, 1280 / max(im.shape[:2]))
    if quad is not None:
        ax, w = (quad[0] + quad[1] - quad[2] - quad[3]) / 2, quad[1] - quad[0]
        k = 1 + loose
        poly = np.float32([quad[0] + ax * .35 * k - w * k, quad[1] + ax * .35 * k + w * k, quad[2] - ax * .7 * k + w * 1.5 * k, quad[3] - ax * .7 * k - w * 1.5 * k])
        x0, y0 = np.clip(poly.min(0), 0, [im.shape[1] - 1, im.shape[0] - 1]).astype(int)
        x1, y1 = np.clip(poly.max(0), 1, [im.shape[1], im.shape[0]]).astype(int)
        if x1 - x0 < 40 or y1 - y0 < 40: return np.zeros((0, 2), "f4"), None
        g = g[y0:y1, x0:x1]
        m = np.zeros_like(g)
        cv2.fillPoly(m, [(poly - [x0, y0]).astype(int)], 255)
        m = cv2.resize(m, None, fx=s, fy=s)
    k, d = sift.detectAndCompute(cv2.resize(g, None, fx=s, fy=s), m)
    return np.float32([p.pt for p in k]).reshape(-1, 2) / s + np.float32([x0, y0]), d


def edges(flat):
    g = cv2.GaussianBlur(cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY).astype("f4"), (0, 0), 1.5)
    return np.log1p(abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)) + abs(cv2.Sobel(g, cv2.CV_32F, 0, 1)))


def polish(ref_edges, flat):
    """Second alignment on the flat neck itself: removes the tilt left by body-only tracking."""
    y0, y1, k = TOP - 22, BOT + 22, .5
    e = cv2.resize(edges(flat)[y0:y1], None, fx=k, fy=k)
    try:
        c, A = cv2.findTransformECC(cv2.resize(ref_edges[y0:y1], None, fx=k, fy=k), e, np.eye(2, 3, dtype="f4"), cv2.MOTION_AFFINE, (3, 25, 1e-4), None, 5)
    except cv2.error:
        return None
    if c < .35: return None
    S = np.array([[k, 0, 0], [0, k, -y0 * k], [0, 0, 1]])
    A = np.linalg.inv(S) @ np.vstack([A, [0, 0, 1]]) @ S
    p = np.float32([[(NUT, TOP), (NUT, BOT), (wire(15), BOT), (wire(15), TOP)]])
    return A if abs(cv2.perspectiveTransform(p, A) - p).max() < 45 else None


def register(ref, cur):
    """Reference neck -> this frame. Returns the transform and how many points agree."""
    if ref[1] is None or cur[1] is None or len(cur[1]) < 8: return None, 0
    ms = [m for m in cv2.BFMatcher().knnMatch(ref[1], cur[1], k=2) if len(m) == 2 and m[0].distance < .75 * m[1].distance]
    if len(ms) < 8: return None, 0
    A, inl = cv2.estimateAffinePartial2D(ref[0][[m[0].queryIdx for m in ms]], cur[0][[m[0].trainIdx for m in ms]], ransacReprojThreshold=3)
    return (None, 0) if A is None else (np.vstack([A, [0, 0, 1]]), int(inl.sum()))


def work_chunk(a):
    """Register the neck every quarter second and interpolate between, unless the picture jumped."""
    work, times, refs = a
    cv2.setNumThreads(1)
    want = set(times)
    anchors = set(np.arange(times[0], times[-1] + .25, .25).round(3)) | {times[0], times[-1]}
    out, held, last = [], [], None

    def locate(im):
        near = last[1] if last else None
        cand = []
        if near:  # fast path: look only around the last position
            f = feats(im, near[2], .25)
            cand = [register(r["f"], f) for r in refs]
        if not cand or max(c[1] for c in cand) < 25:
            f = feats(im)
            cand = [register(r["f"], f) for r in refs]
        j = int(np.argmax([c[1] for c in cand]))
        if cand[j][1] < 15: return None
        return j, cand[j][1], cv2.perspectiveTransform(refs[j]["q"][None], cand[j][0])[0]

    def emit(t, im, pos):
        if pos is None or t not in want: return
        j, n, q = pos
        P = cv2.getPerspectiveTransform(np.float32(q), refs[j]["d"])
        flat = cv2.warpPerspective(im, P, (W, H))
        A = polish(refs[j]["e"], flat)
        if A is not None: flat = cv2.warpPerspective(im, np.linalg.inv(A) @ P, (W, H))
        out.append((t, j, n, cv2.imencode(".jpg", flat, [1, 92])[1]))

    for t, im in read_at(cap(work), sorted(want | anchors)):
        if t not in anchors:
            held.append((t, im)); continue
        pos = locate(im)
        smooth = last and pos and last[1][0] == pos[0] and abs(last[1][2] - pos[2]).max() < .02 * im.shape[1]
        for u, f in held:
            if smooth:
                k = (u - last[0]) / (t - last[0])
                emit(u, f, (pos[0], min(pos[1], last[1][1]), last[1][2] * (1 - k) + pos[2] * k))
            else:
                emit(u, f, locate(f))
        emit(t, im, pos)
        held, last = [], (t, pos) if pos else None
    for u, f in held: emit(u, f, locate(f))
    return out


def refine(flat, last=15):
    """Correct small errors in the marked corners using the fret wires. Returns (transform, fit 0..1).
    A fret pattern moved by one fret looks like a stretched copy of itself, so the nut mark is
    trusted (about 20 px) and only the far end and the perspective are searched freely."""
    g = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY).astype("f4")
    n = np.arange(0, last + 1)
    ideal = wire(n)
    u = (NUT - ideal) / (NUT - wire(12))
    N, F, B, K = np.meshgrid(np.arange(-20, 21, 4), np.arange(-160, 161, 4), np.arange(-64, 65, 8), np.arange(-24, 25, 8), indexing="ij")
    base = ideal + N[..., None] * (1 - u) + F[..., None] * u + B[..., None] * 4 * u * (1 - u)
    total, strips = -.001 * abs(N) - .0002 * abs(F) - .0004 * abs(B) - .001 * abs(K), []
    for sign, y0, y1 in ((-1, TOP + 4, TOP + 20), (1, BOT - 20, BOT - 4)):
        p = g[y0:y1].mean(0)
        p = np.clip(p - cv2.GaussianBlur(p[None], (0, 0), 12)[0], 0, None)
        p = np.minimum(p / (np.percentile(p[int(wire(last)):NUT], 95) + 1e-6), 1)
        soft = cv2.GaussianBlur(p[None], (0, 0), 3)[0]
        soft /= soft.max() + 1e-6
        at = lambda x: soft[np.clip(x, 0, W - 1).astype(int)] * ((x > 0) & (x < W))
        X = base + sign * K[..., None] * u  # K: the far end was marked slightly slanted
        total = total + (at(X).mean(-1) - at((X[..., 1:] + X[..., :-1]) / 2).mean(-1)) / 2
        strips.append((X, p, (y0 + y1) / 2))
    best, fit, src, dst = np.unravel_index(total.argmax(), total.shape), float(total.max()), [], []
    for X, p, y in strips:
        for k, v in zip(n, X[best]):
            w = int(max(5, .16 * (wire(k - 1) - wire(k))))
            lo = max(0, int(v) - w)
            seg = p[lo:int(v) + w + 1]
            if len(seg) > 3 and seg.max() > .35:
                v = lo + float((seg * np.arange(len(seg))).sum() / seg.sum())
            src.append((v, y)); dst.append((wire(k), y))
    # Solve ideal = (a*x + b*y + e) / (c*x + 1). A free homography is unstable: the two rows are too close together.
    v, y, w = np.array([p[0] for p in src]), np.array([p[1] for p in src]) - MID, np.array([p[0] for p in dst])
    keep = np.ones(len(v), bool)
    for _ in range(4):
        A = np.stack([v, y, np.ones_like(v), -v * w], 1)
        a_, b_, e_, c_ = np.linalg.lstsq(A[keep], w[keep], rcond=None)[0]
        err = abs((a_ * v + b_ * y + e_) / (c_ * v + 1) - w)
        keep = err < max(4, 2 * np.median(err))
    shift = np.array([[1, 0, 0], [0, 1, MID], [0, 0, 1.]])
    M = shift @ np.array([[a_, b_, e_], [0, 1, 0], [c_, 0, 1]]) @ np.linalg.inv(shift)
    c = np.float32([[(NUT, TOP), (NUT, BOT), (wire(12), BOT), (wire(12), TOP)]])
    moved = abs(cv2.perspectiveTransform(c, M) - c).max()
    return (M, fit) if fit >= .15 and moved < 220 and np.median(err) < 5 else (np.eye(3), min(fit, .14))


def grid(im, txt=""):
    o = im.copy()
    for n in range(1, 21):
        x = int(wire(n))
        cv2.line(o, (x, 40), (x, TOP - 4), (0, 255, 255), 1)
        cv2.putText(o, str(n), (int((wire(n) + wire(n - 1)) / 2) - 8, 36), 0, .5, (0, 255, 0), 1)
    for s in range(6): cv2.line(o, (NUT + 3, int(string_y(s))), (NUT + 14, int(string_y(s))), (0, 255, 0), 1)
    cv2.putText(o, txt, (4, 14), 0, .5, (255, 255, 255), 1)
    return o


def mark(work):
    """Check the marked corners on single frames (seconds), correct them, write mark.jpg."""
    refs, sheet = load(work, "neck.json"), []
    for i, r in enumerate(refs):
        t, im = next(read_at(cap(work), [r["t"]]))
        q, d = corners(r)
        P = cv2.getPerspectiveTransform(q, d)
        raw = cv2.warpPerspective(im, P, (W, H))
        M, fit = refine(raw)
        r["fitted"] = cv2.perspectiveTransform(d[None], np.linalg.inv(M @ P))[0].round(1).tolist()
        sheet += [grid(raw, f"ref {i} t={t}: as marked"), grid(cv2.warpPerspective(raw, M, (W, H)), f"ref {i}: corrected, fit {fit:.2f}")]
        print(f"reference {i}: fit {fit:.2f} " + ("good" if fit > .25 else "weak: mark the corners again more precisely, or pick a frame with less of the hand in view"))
    save(work, "neck.json", refs)
    cv2.imwrite(str(Path(work) / "mark.jpg"), np.vstack(sheet))
    print("Look at mark.jpg: in the corrected rows the nut must sit at the right end and every yellow tick on a fret wire.")


def track(work):
    J, refs = load(work, "notes.json"), load(work, "neck.json")
    if not all("fitted" in r for r in refs): sys.exit("Run 'neck.py mark' first and check mark.jpg.")
    for r in refs:
        t, im = next(read_at(cap(work), [r["t"]]))
        q, d = np.float32(r["fitted"]), corners(r)[1]
        r["q"], r["d"], r["f"] = q, d, feats(im, q)
        r["e"] = edges(cv2.warpPerspective(im, cv2.getPerspectiveTransform(q, d), (W, H)))
    on = sorted({round(n["t"], 3) for n in J["notes"] if "ghost" not in n})
    # Evenly spaced frames, not just the note times: fingers.py also has to find out if sound and picture are in sync.
    want = np.arange(0, J["duration"] - .1, .05).round(3).tolist()
    n = max(1, min(6, (os.cpu_count() or 2) - 2))
    with mp.get_context("spawn").Pool(n) as p:
        got = sorted(sum(p.map(work_chunk, [(work, c.tolist(), refs) for c in np.array_split(want, n * 3) if len(c)], chunksize=1), []), key=lambda g: g[0])
    if len(got) < len(want) * .5:
        print(f"WARNING: neck found in only {len(got)} of {len(want)} frames. Mark another reference frame for the missing shots.")
    img = [cv2.imdecode(g[3], 1) for g in got]
    ref, bgs, sheet = np.array([g[1] for g in got]), [], []
    for j, r in enumerate(refs):
        ix = np.where(ref == j)[0]
        if not len(ix):
            print(f"reference {j} (t={r['t']}) was never the best match"); bgs.append(np.zeros((H, W, 3), "u1")); continue
        pick = ix[np.linspace(0, len(ix) - 1, min(len(ix), 151)).astype(int)]
        bgs.append(np.median([img[i] for i in pick], 0).astype("u1"))  # the hand moves, so the median is the empty fretboard
        print(f"reference {j}: {len(ix)} frames")
        sheet.append(grid(bgs[-1], f"reference {j}: empty fretboard"))
        for i in ix[np.linspace(0, len(ix) - 1, 5).astype(int)]: sheet.append(grid(img[i], f"t={got[i][0]:.2f}"))
    cv2.imwrite(str(Path(work) / "grid.jpg"), np.vstack(sheet))
    flat = [g[3] for g in got]
    np.savez(Path(work) / "hand.npz", t=[g[0] for g in got], ref=ref, inliers=[g[2] for g in got], bg=np.stack(bgs), size=[len(f) for f in flat], data=np.concatenate(flat))
    gaps = [t for t in on if min(abs(t - g[0]) for g in got) > .15]
    print("Now look at grid.jpg: yellow ticks must sit on the fret wires, and tick 1 on the first fret.")
    print(f"{len(got)} frames flattened. Notes with no view of the neck: {len(gaps)}" + (f", first at {gaps[0]:.2f}s" if gaps else ""))


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("shots", "mark", "track"): sys.exit(__doc__)
    {"shots": shots, "mark": mark, "track": track}[sys.argv[1]](sys.argv[2])
