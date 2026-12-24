#!/usr/bin/env python3
"""Video or audio -> WORK/notes.json (every note: time, length, pitch, confidence, attack)."""
import argparse, subprocess, sys, types
from pathlib import Path
import numpy as np
from common import MODEL, load, name, save

SEG, HOP, FPS = 160000, 80000, 100


def load_model():
    import torch
    # The package imports audioread only for file loading, which ffmpeg does here.
    sys.modules.setdefault("audioread", types.SimpleNamespace(ffdec=types.SimpleNamespace(FFmpegAudioFile=None)))
    import matplotlib
    matplotlib.use("Agg")
    from piano_transcription_inference.models import Regress_onset_offset_frame_velocity_CRNN as Net
    try:
        from numpy._core import multiarray as M
    except ImportError:
        from numpy.core import multiarray as M
    ok = [(M._reconstruct, "numpy.core.multiarray._reconstruct"), (M.scalar, "numpy.core.multiarray.scalar"), np.ndarray, np.dtype]
    ok += [type(np.dtype(t)) for t in ("f4", "f8", "i4", "i8", "u1", "?")]
    with torch.serialization.safe_globals(ok):  # weights-only: the checkpoint cannot run code
        w = torch.load(MODEL, map_location="cpu", weights_only=True)["model"]
    net = Net(frames_per_second=FPS, classes_num=88)
    net.load_state_dict(w)
    return net.eval()


def posterior(net, x, dev, shift):
    """Model output over overlapping windows; only the middle of each window is kept."""
    import torch
    x = np.concatenate([np.zeros(HOP // 2 + shift, "f4"), x, np.zeros(SEG, "f4")])
    n = (len(x) - SEG) // HOP + 1
    segs = np.stack([x[i * HOP:i * HOP + SEG] for i in range(n)])
    out = {}
    with torch.no_grad():
        for i in range(0, n, 4):
            for k, v in net(torch.from_numpy(segs[i:i + 4]).to(dev)).items():
                out.setdefault(k, []).append(v[:, 250:750].float().cpu().numpy())
    skip = (HOP // 2 + shift - SEG // 4) // 160
    out = {k: np.concatenate(v).reshape(-1, 88) for k, v in out.items()}
    return {k: v[skip:] if skip >= 0 else np.pad(v, ((-skip, 0), (0, 0))) for k, v in out.items()}


def cents_off(x, sr):
    """How far the guitar is from A=440, in cents."""
    from scipy.signal import stft
    f, _, Z = stft(x, sr, nperseg=16384, noverlap=12288)
    M, c = np.log(abs(Z) + 1e-9), []
    for j in range(M.shape[1]):
        for i in np.argsort(M[:, j])[-12:]:
            if 100 < f[i] < 1500 and M[i, j] > M[i - 1, j] and M[i, j] >= M[i + 1, j]:
                a, b, d = M[i - 1:i + 2, j]
                c.append(69 + 12 * np.log2((i + (a - d) / (2 * (a - 2 * b + d))) * sr / 16384 / 440))
    if not c:
        return 0.0
    z = np.exp(2j * np.pi * np.array(c)).mean()
    return float(np.angle(z) / (2 * np.pi) * 100)


def without_backing(x, sr):
    """Two filtered copies for the two passes: bass and kick removed, then drums removed as well."""
    import librosa
    from scipy.signal import butter, sosfiltfilt
    hp = sosfiltfilt(butter(6, 140, "hp", fs=sr, output="sos"), x)
    out = [hp, librosa.effects.harmonic(hp, kernel_size=31)]
    return [(v / abs(v).max()).astype("f4") for v in out]


def events(post, onset):
    from piano_transcription_inference.utilities import RegressionPostProcessor as P
    ev, _ = P(FPS, classes_num=88, onset_threshold=onset, offset_threshold=.3, frame_threshold=.1, pedal_offset_threshold=.2).output_dict_to_midi_events(dict(post))
    r = post["reg_onset_output"]
    return sorted([float(e["onset_time"]), float(e["offset_time"]), int(e["midi_note"]),
                   float(r[max(0, int(e["onset_time"] * FPS) - 3):int(e["onset_time"] * FPS) + 4, e["midi_note"] - 21].max())] for e in ev)


class Attack:
    """Evidence measured straight from the audio, independent of the model."""

    def __init__(s, x, sr, cents):
        from scipy.signal import stft
        s.x, s.sr, s.tune = x, sr, 2 ** (cents / 1200)
        f, s.t, Z = stft(x, sr, nperseg=512, noverlap=384)
        P = abs(Z) ** 2
        s.bands = [10 * np.log10(P[(f > a) & (f < b)].sum(0) + 1e-10) for a, b in ((5000, 14000), (1800, 5000))]

    def noise(s, T):  # pick/nail burst: strong when plucked, weak when slurred
        out = []
        for b in s.bands:
            pre, hit = b[(s.t > T - .07) & (s.t < T - .02)], b[(s.t > T - .02) & (s.t < T + .045)]
            out.append(float(hit.max() - np.median(pre)) if len(pre) and len(hit) else 0.)
        return out

    def rise(s, T, p, harmonics=(1, 2, 3)):  # does this pitch actually get louder here?
        k, best = int(.09 * s.sr), 0
        w, tt = np.hanning(k), np.arange(k) / s.sr
        for h in harmonics:
            e, a = np.exp(-2j * np.pi * 440 * 2 ** ((p - 69) / 12) * s.tune * h * tt) * w, []
            for u in (T - .1, T + .03):
                y = s.x[max(0, int(u * s.sr)):][:k]
                a.append(abs((y * e[:len(y)]).sum()))
            best = max(best, a[1] / (a[0] + .02))
        return float(best)

    def level(s, T):
        y = s.x[int(T * s.sr):][:int(.12 * s.sr)]
        return float(20 * np.log10(np.sqrt((y ** 2).mean() + 1e-12)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("media", nargs="?")
    ap.add_argument("--work", default="tab-work")
    ap.add_argument("--start", type=float, help="skip talking or titles before this second")
    ap.add_argument("--end", type=float)
    ap.add_argument("--backing", action="store_true", help="the guitar plays over a backing track, bass or drums")
    ap.add_argument("--reuse", action="store_true", help="skip the slow model step and reuse the last result")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    import torch, librosa
    from scipy.io import wavfile
    if a.selftest:
        load_model()
        print("model loads: ok")
        return
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(["ffmpeg", "-v", "error", "-y", "-i", a.media, "-vn", "-ac", "1", "-ar", "44100", str(work / "audio.wav")])
    sr, x = wavfile.read(work / "audio.wav")
    x = x.astype("f4") / 32768
    if abs(x).max() < 1e-3:
        sys.exit("The audio track is silent.")
    x /= abs(x).max()
    y = x.copy()
    if a.start: y[:int(a.start * sr)] = 0
    if a.end: y[int(a.end * sr):] = 0
    versions = without_backing(y, sr) if a.backing else [y, y]
    cents = cents_off(versions[-1], sr)
    ratio = 2 ** (cents / 1200) if abs(cents) > 15 else 1.0  # retune to A=440 so the model hears centred notes
    if a.reuse:
        post, dev = dict(np.load(work / "posterior.npz")), "saved result"
    else:
        net, m = load_model(), [librosa.resample(v, orig_sr=sr, target_sr=16000 * ratio) for v in versions]
        dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        shifts = (0, HOP // 2)  # two passes with different window positions, averaged: fewer false notes
        try:
            passes = [posterior(net.to(dev), v, dev, s) for v, s in zip(m, shifts)]
        except (RuntimeError, NotImplementedError) as e:
            print(f"{dev} failed ({str(e)[:80]}), using CPU")
            dev = "cpu"
            passes = [posterior(net.to(dev), v, dev, s) for v, s in zip(m, shifts)]
        n = min(len(p["frame_output"]) for p in passes)
        post = {k: (passes[0][k][:n] + passes[1][k][:n]) / 2 for k in passes[0]}
        np.savez_compressed(work / "posterior.npz", **post)
    att, notes, faint = Attack(versions[0] if a.backing else x, sr, cents), [], []
    sure = events(post, .3)
    for t, off, p, c in events(post, .1):
        if not 36 <= p <= 90 or (a.end and t / ratio > a.end) or t / ratio > len(x) / sr: continue  # outside a guitar: drums, cymbals
        real = any(q[2] == p and abs(q[0] - t) < .05 for q in sure)
        T = t / ratio
        d = dict(t=round(T, 3), off=round(off / ratio, 3), p=p, name=name(p), conf=round(c, 2), rise=round(att.rise(T, p), 1))
        (notes if real else faint).append(d)
    typical = np.median([att.level(d["t"]) for d in notes]) if notes else 0
    for i, d in enumerate(notes):
        d["id"] = i
        d["noise"] = [round(v, 1) for v in att.noise(d["t"])]
        dur = d["off"] - d["t"]
        near = notes[max(0, i - 8):i + 8]
        if any(e["p"] == d["p"] and 0 < e["t"] - d["t"] < .08 for e in near) and dur < .07: d["ghost"] = "double trigger"
        elif att.level(d["t"]) < typical - 30: d["ghost"] = "far quieter than the playing"
        elif d["conf"] < .6 and d["rise"] > 4 and att.rise(d["t"], d["p"], (1,)) < 2: d["doubt"] = "may be an overtone of a lower note, or a real octave"
        if "ghost" not in d and d["conf"] < .4 and any(e is not d and abs(e["t"] - d["t"]) < .03 and e["conf"] > .7 for e in near): d["ghost"] = "unsure, beside a stronger note"
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
    save(work, "notes.json", dict(media=str(Path(a.media).resolve()), duration=round(len(x) / sr, 2), cents=round(cents, 1), tempo=round(float(np.atleast_1d(tempo)[0]), 1),
                                  beats=[round(float(b), 2) for b in beats], notes=notes, faint=faint))
    keep = [d for d in notes if "ghost" not in d]
    print(f"{len(keep)} notes, {name(min(d['p'] for d in keep))} to {name(max(d['p'] for d in keep))}, tuning {cents:+.0f} cents, tempo guess {float(np.atleast_1d(tempo)[0]):.0f}, ran on {dev}")
    alone = [d for i, d in enumerate(keep) if min([d["t"] - keep[i - 1]["t"]] if i else [9], default=9) > 3 and (i + 1 == len(keep) or keep[i + 1]["t"] - d["t"] > 3)]
    for lab, L in (("isolated, may be a knock or talking", alone), ("kept but doubtful, overtone or real octave", [d for d in keep if "doubt" in d]), ("left out as ghosts", [d for d in notes if "ghost" in d]), ("faint, check if a chord or run looks incomplete", [d for d in faint if d["rise"] > 2])):
        print(lab + ":", ", ".join(f"{d['t']:.2f} {d['name']}" for d in L) or "none")


if __name__ == "__main__":
    main()
