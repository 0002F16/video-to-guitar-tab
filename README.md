# Video to guitar tab

A [Claude](https://claude.com/claude-code) skill that turns a video of someone playing guitar into a clean, print-ready PDF tab.

Drop in a video, ask for the tab, get a PDF. It listens for the notes and **watches the player's hand** to work out which string and fret each one was played on.

![Example tab made with this skill](examples/greensleeves.png)

*Example output, exactly as the scripts made it from the audio-only test recording in `tests/`. [Open the PDF](examples/greensleeves.pdf)*

## What you get

- String and fret positions taken from the player's actual hand, when the neck is visible
- Rhythm, bar lines, time signatures, pickups and tuplets
- Chord names, sections and tempo
- Hammer-ons, pull-offs, slides, bends, vibrato, rolled chords, grace notes and let-ring
- Any tuning, with or without a capo; acoustic or electric; solo or over a backing track
- A PDF set in an open book typeface, letter or A4, ready to print

Everything runs on your own computer. The video is not uploaded to a transcription service. Claude does look at still frames and note lists from it while checking the result.

## Install

**1. You need**

| | |
|---|---|
| Computer | Mac with Apple silicon, Windows, or Linux. 8 GB of memory, 3 GB of free disk space. No graphics card needed; one is used if you have it |
| [Claude Code](https://claude.com/claude-code) | In the terminal or the desktop app |
| Python | 3.10 to 3.13 |
| ffmpeg | Mac: `brew install ffmpeg` · Ubuntu: `sudo apt install ffmpeg` · Windows: `winget install ffmpeg` |

**2. Add the skill**

Mac or Linux:

```bash
git clone https://github.com/0002F16/video-to-guitar-tab ~/.claude/skills/video-to-guitar-tab
```

Windows (PowerShell):

```powershell
git clone https://github.com/0002F16/video-to-guitar-tab "$HOME\.claude\skills\video-to-guitar-tab"
```

**3. Run the one-time setup** (about 400 MB to download, a few minutes)

```bash
python3 ~/.claude/skills/video-to-guitar-tab/scripts/setup.py
```

On Windows use `python` instead of `python3`. You can also skip this step; Claude offers to run it the first time.

Start a new Claude Code session afterwards so it finds the skill.

## Use

Attach the video or give its path, and ask:

> Make a guitar tab of ~/Downloads/my-video.mp4

It helps to mention anything you already know:

> Tab this out. It's in drop D with a capo on 2, and the song starts at 0:12.

> Tab the guitar in this cover. There's a backing track.

Then ask for changes in plain words: "bar 12 should be played at the 7th fret", "add section names", "make it A4".

## How accurate is it?

Measured, not promised:

| Test | Result |
|---|---|
| Notes found, solo jazz guitar video, 625 hand-checked notes | 623 found, 2 extra |
| String and fret, same video, before any review | 98% match |
| String and fret from sound alone, same video | 61% match |
| String and fret, a moving lead-guitar clip with the nut out of frame, 66 notes | 58 match (14 from sound alone) |
| Notes found, synthetic test piece with known notes (`tests/`) | 60 of 64, none extra |

The reference tab for the first video was itself made with an early version of these scripts and then checked by hand against the film, so treat those figures as a best case.

**Works best with** one guitar, clear sound, and the whole neck in view.

**Harder, so check the result by ear:**

- Guitar over a backing track. Notes from the track get mixed in, and low chord notes can be missed
- Heavy distortion, fast strumming, or two guitars
- Notes exactly an octave above a bass note struck at the same moment
- Hammer-ons and pull-offs, which are hard to tell from soft picking. The skill marks only the ones it has good evidence for

Time: on an M1 MacBook with 8 GB, the scripts need about 3 minutes for a 2.5-minute video. Claude's review takes longer than that, and more for busy pieces.

## How it works

1. **Hear.** A neural network trained on guitar recordings finds every note's pitch, start and end. Two passes are averaged to cut false notes.
2. **See.** Claude marks the neck once per camera angle. The scripts then follow it through the video, even when the guitar swings or the nut is out of frame, flatten it and find the hand by comparing it with the empty fretboard, so skin tone and guitar colour don't matter. They also check whether sound and picture are in sync.
3. **Place.** The easiest path through all possible positions that agrees with the picture.
4. **Review.** Claude looks at a picture of the hand for every note and fixes what doesn't fit, then sets bar lines and chords.
5. **Engrave.** A PDF, with checks that no note was lost and every fret sounds the pitch that was heard.

<details>
<summary>Files, and running it without Claude</summary>

| | |
|---|---|
| `SKILL.md` | The instructions Claude follows |
| `scripts/setup.py` | Installs into `~/.cache/video-to-guitar-tab` (set `GUITAR_TAB_HOME` to change it) |
| `scripts/transcribe.py` | Sound to notes |
| `scripts/neck.py` | Finds and follows the neck |
| `scripts/fingers.py` | Picks strings and frets, draws the review pictures |
| `scripts/score.py` | Bars, beats and chords |
| `scripts/marks.py` | Evidence for slurs, bends and vibrato |
| `scripts/engrave.py` | The PDF |
| `references/song-json.md` | Every setting for a song |
| `tests/test_pipeline.py` | End-to-end test |
| `tests/test_neck.py` | Neck tracking test |
| `tests/test_capo.py` | Capo numbering test |

You can run the scripts by hand in that order; `SKILL.md` explains each step.

To uninstall, delete the skill folder and `~/.cache/video-to-guitar-tab`.

</details>

## Problems

| | |
|---|---|
| Claude doesn't use the skill | Start a new session, or ask for it by name: "use the video-to-guitar-tab skill" |
| `ffmpeg not found` | Install it (see above) and open a new terminal |
| "Python 3.10-3.13 is needed" | Run setup with a specific version, e.g. `python3.12 .../setup.py` |
| "checksum mismatch" | The download was cut off. Run setup again |
| Frets are all wrong | Tell Claude the tuning and capo |

Anything else: [open an issue](https://github.com/0002F16/video-to-guitar-tab/issues) with the error message.

## Please respect the music

A tab of someone else's song is usually covered by that song's copyright. Making one to learn from is one thing; publishing or selling it normally needs permission from the rights holder. Credit the player you learned from.

## Credits

- Guitar model by Xavier Riley and colleagues, from [midi-transcription-models](https://huggingface.co/xavriley/midi-transcription-models) (MIT). Papers: [High Resolution Guitar Transcription via Domain Adaptation](https://arxiv.org/abs/2402.15258) and [GAPS](https://arxiv.org/abs/2408.08653)
- Network code from [piano_transcription_inference](https://github.com/qiuqiangkong/piano_transcription_inference) by Qiuqiang Kong (MIT)
- [STIX Two](https://github.com/stipub/stixfonts) typeface (SIL Open Font License) and [DejaVu](https://dejavu-fonts.github.io) for fret numbers

The code is under the [MIT licence](LICENSE). The fonts keep their own licences, in [assets/fonts](assets/fonts).
