#!/usr/bin/env python3
"""Tab numbers count from the capo, and a tab made for another capo is refused.
Run with the skill's Python:  python tests/test_capo.py"""
import json, subprocess, sys, tempfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
# capo on 2: open low E sounds F#2; real fret 5 on the A string is written 3
NOTES = [("F#2", 42, "6/0"), ("D3", 50, "5/3"), ("F#4", 66, "1/0"), ("A4", 69, "1/3")]


def main():
    out = Path(tempfile.mkdtemp())
    run = lambda f, *a: subprocess.run([sys.executable, str(SCRIPTS / f), str(out), *map(str, a)], capture_output=True, text=True)
    notes = [dict(id=i, t=.5 + i * .5, off=.9 + i * .5, p=p, name=n, conf=.9) for i, (n, p, _) in enumerate(NOTES)]
    (out / "notes.json").write_text(json.dumps({"notes": notes, "duration": 3}))
    song = {"capo": 2, "downbeats": [.5, 2.5], "fix": {str(i): sf for i, (_, _, sf) in enumerate(NOTES)}}
    (out / "song.json").write_text(json.dumps(song))
    for a in (["fingers.py"], ["score.py"], ["engrave.py", out / "a.pdf"]):
        r = run(*a)
        assert r.returncode == 0, r.stderr
    placed = [f"{n['s']}/{n['f']}" for n in json.loads((out / "fingers.json").read_text())]
    assert placed == [sf for _, _, sf in NOTES], placed
    (out / "song.json").write_text(json.dumps(song | {"capo": 0}))  # capo changed, positions not redone
    r = run("engrave.py", out / "b.pdf")
    assert r.returncode and "counted from the capo" in r.stderr and not (out / "b.pdf").exists(), r.stderr
    print("all checks passed")


if __name__ == "__main__":
    main()
