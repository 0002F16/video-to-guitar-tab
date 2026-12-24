---
name: video-to-guitar-tab
description: Turn a video or audio recording of someone playing guitar into an accurate, print-ready PDF guitar tab, with string and fret positions read from the player's hand on film, rhythm, chord names, hammer-ons, pull-offs, slides, bends and let-ring. Use this skill whenever the user gives a guitar video or recording (mp4, mov, mkv, webm, mp3, wav, m4a) and wants it transcribed, tabbed out, notated or "figured out", asks for tabs or sheet music of a guitar performance, solo, riff, lick or cover, or asks what someone is playing on guitar, even if they never say "PDF" or "tab". Also use it to correct, restyle or re-export a tab made with it earlier.
---

# Video to guitar tab

Scripts do the measuring; you do the listening-between-the-lines: marking the neck, judging doubtful notes, choosing bar lines, naming chords. Your review is what turns a good machine guess into a tab someone can trust, so do not skip steps 5 to 7.

`SKILL` below means this folder and `WORK` a new folder for this song. Keep `WORK` outside the user's project files (a temporary folder is fine) unless they want it. All decisions live in one file, `WORK/song.json`, so any change is: edit it, rerun from the step it affects. Read [references/song-json.md](references/song-json.md) before writing it.

## 1. Setup (first time only)

```bash
python3 SKILL/scripts/setup.py --check
```

If it is not ready, tell the user that setup downloads about 400 MB (Python packages from pypi.org, a 99 MB guitar model from huggingface.co) into `~/.cache/video-to-guitar-tab`, takes a few minutes, and needs `ffmpeg`. Once they agree, run `python3 SKILL/scripts/setup.py`. It needs Python 3.10 to 3.13. It prints the `python:` to use for every script below, written here as `PY`.

If the user gave a link rather than a file, ask them for the file.

## 2. Find the notes

```bash
PY SKILL/scripts/transcribe.py "VIDEO" --work WORK
```

- Add `--backing` when the guitar plays over a track, drums, bass or a band.
- Add `--start 12 --end 95` to skip talking, titles or applause.
- About half the clip's length on a recent Mac or a GPU, up to twice its length on an older CPU. Run long clips in the background. `--reuse` repeats everything except the slow model step.

Read the output. "Doubtful" notes were kept and "ghosts" were left out; both are settled in step 5. A tuning offset near ±50 cents, or notes below E2, suggests a capo or an altered tuning: work it out now, since every position depends on it.

## 3. Read the hand from the video

Skip this for audio files or if the neck is never visible; fingering then falls back to the easiest playable positions. Say so in the final message, because that matches the real player only about 60% of the time, against about 98% with a clear view.

```bash
PY SKILL/scripts/neck.py shots WORK
```

Look at `shots.jpg`. For each camera angle (cuts back to the same angle count once) open one `shotN.png` where most frets are visible. Crop and enlarge around the neck to place these four points within a few pixels, in full-image coordinates, and write `WORK/neck.json`:

```json
[{"t": 14.395, "end_fret": 12, "nut_bass": [1058, 1199], "nut_treble": [1047, 1267], "end_treble": [571, 1109], "end_bass": [581, 1042]}]
```

`t` is the time printed for that frame. `nut_*` are the two ends of the nut and `end_*` the two ends of fret wire `end_fret`, on the bass (low E) and treble edge of the fretboard. Use 12 (the double dot) when you can see it, otherwise any clear fret from 7 up. Count the wires from the nut to be sure: a one-fret error spoils everything. With a capo, still mark the real nut.

**Nut out of frame?** Mark the fret wires you can see instead, at least 4 and better 8 or more, each as `[bass end, treble end]`:

```json
[{"t": 0.2, "frets": {"7": [[91, 575], [89, 750]], "8": [[180, 595], [182, 764]], "12": [[433, 646], [450, 804]], "15": [[557, 668], [579, 825]]}}]
```

Number them from the inlays: counting from the nut, the double dot comes just before wire 12, single dots just before wires 3, 5, 7, 9, 15, 17 and 19.

```bash
PY SKILL/scripts/neck.py mark WORK
```

Open `mark.jpg`. In the "corrected" rows (or "from N frets") every tick must sit on a wire and the inlay dots inside frets 3, 5, 7, 9 and 12, with the nut, if visible, at the right end. If not, fix the points and repeat; this takes a second. Then:

```bash
PY SKILL/scripts/neck.py track WORK
```

It matches every frame with your reference, then follows the neck frame by frame wherever that match is poor, such as when the guitar swings or blurs. Check `grid.jpg` the same way. If many frames are missing, add a reference for the angle it lost.

## 4. Place the notes

**Capo.** Look for one in the shots before placing anything, and set `"capo"` in `song.json` to the real fret it sits on. From then on:

- Every fret in the tab, in `fix` and in your messages counts from the capo: the capo is 0, so real fret 8 with a capo on 1 is written 7.
- The ruler above the review strips shows real frets from the nut, because it follows the picture. Subtract the capo before typing a number read from it.
- Chord names are at sounding pitch, not the shape. Say so in `tempo` or `text` when there is a capo.
- After changing `capo` or `tuning`, rerun `fingers.py` and `score.py`, and recheck every `fix`.

```bash
PY SKILL/scripts/fingers.py WORK
```

If it cannot tell whether sound and picture are in step, compare a clear hand move with its chord using `fingers.py WORK --frames 12 15`, then set `"sync"`. Many phone clips are off by 0.1 s or more.

## 5. Review every position

Open every `review*.jpg`. Each strip shows the flattened neck at one note or chord; circles are the chosen positions, green when a fingertip is there, magenta when not confirmed. Fix what the picture contradicts. Look for:

- **Hand elsewhere.** Circles far from the hand: use the same pitch at the string and fret where the fingers are (`fix`).
- **Open string or fretted?** The picture cannot show an open string. If the hand is around the 5th fret and a note is given as open, it is usually fretted, unless it rings on through a position change.
- **No hand on the neck.** The sound is an open string, or the backing track: `drop` it.
- **Incomplete chords.** The hand holds a clear shape but a tone is missing. Check the "faint" list from step 2 and `add` the note if the shape and the sound both support it. Notes an octave above a simultaneous bass note are the model's usual miss.
- **Repeated passages** should normally be fingered the same way.

Prefer leaving a note out over inventing one. Rerun `fingers.py` after edits and look again at what changed. IDs stay the same as long as `transcribe.py` is not run without `--reuse`.

## 6. Bars, chords and articulation

```bash
PY SKILL/scripts/score.py WORK --beats
```

This suggests a beat and downbeats. Check them musically: bass notes and chord changes usually fall on the downbeat, the snare on 2 and 4, and phrases start at the same place in the bar. If the tempo is half or double what you would tap, add `--bpm`. For free playing, set `"rubato": true` and choose downbeats from the bass notes and harmony. Put `downbeats` in `song.json` (one per bar line, plus the end of the last bar), then:

```bash
PY SKILL/scripts/score.py WORK
```

Read all of it. Fix bars marked "unsure rhythm", and any rhythm odder than the music sounds: a wrong downbeat shows up as syncopation everywhere. Name the chords from the "sounds like" hints, the bass and the key, then rerun; it reports chords that disagree with the notes. Passing notes are normal; a wrong third or root is not.

```bash
PY SKILL/scripts/marks.py WORK
```

This lists evidence for slurs, bends and vibrato. The evidence is weak on its own: compare the number of candidates with the number expected by chance. Mark a slur only when the quiet attack agrees with fast same-string movement or with the hand in the review strips; when the whole hand shifts, it is a slide. Leave everything else as plucked. The PDF has no way to show doubt, so a wrong mark is worse than a missing one.

## 7. Engrave and check

```bash
PY SKILL/scripts/engrave.py WORK "Title - Player - guitar tab.pdf"
```

It stops if any note, chord or mark was lost, or if a fret, counted from the capo, does not give the pitch that was heard. Turn the pages into images and look at every one for collisions, crowded bars and wrong text. The design is deliberate (book typeface, no notation key, letter or A4), so change content through `song.json`, not the style, unless asked.

Save the PDF where the user asked, or beside their other files, and never overwrite a file you did not make.

## 8. Report

In a few plain sentences: where the PDF is, how many bars and notes, whether positions came from the video or from sound alone, which passages are least certain (with times), and what you left out. With a capo, say that the numbers count from it. Do not claim a playthrough nobody has done. If the piece is probably under copyright and the user talks about selling or publishing, mention once that this needs permission from the rights holder.
