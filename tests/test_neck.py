#!/usr/bin/env python3
"""Checks neck tracking on a drawn guitar with known answers: the nut is out of frame and the neck swings.
  python tests/test_neck.py"""
import os, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import cv2
import numpy as np
import neck
from common import save

FPS, SEC, SIZE = 24, 4, (960, 540)
rng = np.random.default_rng(1)


def guitar():
    im = cv2.GaussianBlur(rng.integers(60, 200, (neck.H, neck.W, 3), "u1"), (0, 0), 4)  # body and strap: something to hold on to
    im[neck.TOP:neck.BOT] = (30, 34, 40)
    for n in range(23): cv2.line(im, (int(neck.wire(n)), neck.TOP), (int(neck.wire(n)), neck.BOT), (210, 210, 210), 2)
    for n in (3, 5, 7, 9, 15, 17, 19): cv2.circle(im, (int((neck.wire(n) + neck.wire(n - 1)) / 2), int(neck.MID)), 5, (230, 230, 230), -1)
    return im


def pose(t):
    """Flat neck -> picture. Turns, shifts and zooms like a player who moves."""
    a, z = np.radians(8 + 7 * np.sin(2.2 * t)), .85 + .08 * np.sin(1.3 * t)
    c, s = z * np.cos(a), z * np.sin(a)
    return np.array([[c, -s, 60 + 40 * np.sin(1.7 * t)], [s, c, 150 + 45 * np.cos(2 * t)], [0, 1e-4, 1]])


def error(P, t, x=np.float32([[(neck.wire(n), y) for n in (9, 12, 15) for y in (neck.TOP, neck.BOT)]])):
    return np.linalg.norm(cv2.perspectiveTransform(cv2.perspectiveTransform(x, pose(t)), P) - x, axis=2).max()


def main():
    with tempfile.TemporaryDirectory() as w:
        art, room = guitar(), cv2.GaussianBlur(rng.integers(0, 255, (SIZE[1], SIZE[0], 3), "u1"), (0, 0), 6)
        v = cv2.VideoWriter(f"{w}/v.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
        for i in range(FPS * SEC):
            sub = [cv2.warpPerspective(art, pose((i + d) / FPS), SIZE, dst=room.copy(), borderMode=cv2.BORDER_TRANSPARENT) for d in (-.25, 0, .25)]
            v.write(np.mean(sub, 0).astype("u1"))  # motion blur
        v.release()
        save(w, "notes.json", dict(media=f"{w}/v.mp4", duration=SEC, notes=[dict(t=1., p=60)]))
        ends = lambda n: cv2.perspectiveTransform(np.float32([[(neck.wire(n), neck.TOP), (neck.wire(n), neck.BOT)]]), pose(0))[0].round().tolist()
        assert cv2.perspectiveTransform(np.float32([[(neck.NUT, neck.TOP)]]), pose(0))[0, 0, 0] > SIZE[0], "the nut should be out of frame"
        save(w, "neck.json", [dict(t=0., frets={str(n): ends(n) for n in range(7, 16)})])
        neck.mark(w)
        neck.track(w)
        z = np.load(f"{w}/hand.npz")
        e = np.array([error(P, round(t * FPS) / FPS) for t, P in zip(z["t"], z["P"])])
        print(f"whole tracker: {len(e)} frames, error median {np.median(e):.1f}, worst {e.max():.1f} px")
        assert len(e) >= 75 and e.max() < 12  # the narrowest fret here is about 45 px wide
        # the frame-by-frame part alone, across the whole clip and back
        im = next(neck.read_at(neck.cap(w), [0.]))[1]
        r = dict(d=neck.corners(neck.load(w, "neck.json")[0])[1])
        for a, b in ((0., SEC - .2), (SEC - .2, 0.)):
            P = np.linalg.inv(pose(0.))
            r["e"], r["m"] = neck.edges(cv2.warpPerspective(im, P, (neck.W, neck.H))), neck.seen(P, im.shape)
            want = np.arange(.1, SEC - .25, .25).round(3).tolist()
            got = neck.follow((w, r, 0, np.linalg.inv(pose(a)), a, b, want))
            e = [error(g[4], round(g[0] * FPS) / FPS) for g in got]
            print(f"following {'back' if b < a else 'forward'}: {len(got)} of {len(want)} frames, worst error {max(e):.1f} px")
            assert len(got) == len(want) and max(e) < 12
    print("all checks passed")


if __name__ == "__main__": main()
