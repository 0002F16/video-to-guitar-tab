# song.json

One file per song, in the work folder. Everything is optional except `downbeats`, which `score.py` needs. Note ids are the `#numbers` printed by the scripts and on the review strips; times are seconds in the recording.

```json
{
  "title": "Greensleeves",
  "subtitle": "As performed by A. Player",
  "credits": "Traditional",
  "paper": "letter",

  "tuning": ["E2", "A2", "D3", "G3", "B3", "E4"],
  "capo": 0,
  "sync": -0.1,

  "drop": [12, 40],
  "keep": [55],
  "add": [{"t": 14.6, "off": 14.9, "p": "C#5"}],
  "fix": {"31": "3/4", "10000": "1/9"},

  "time": "4/4",
  "downbeats": [0.52, 3.21, 5.9, 8.6],
  "meters": {"4": "5/4"},
  "rubato": false,
  "rhythm": {"2": "4:0,1,2,3 | 2:0,1 | 3:0,1,2 | 1:0"},

  "chords": [[0.52, "Am7"], [3.21, "D7/F#"]],
  "marks": {"17": "H", "18": "P"},
  "grace": [16], "not_grace": [24],
  "rolls": [[25.19, 25.30]], "no_auto_rolls": false,
  "fermata": [80],

  "sections": {"1": "Intro", "9": "A"},
  "text": {"8": "rit."},
  "tempo": "Freely"
}
```

| Key | Meaning |
|---|---|
| `credits` | Shown top right, e.g. the composer |
| `paper` | `letter` or `a4` |
| `tuning` | Open strings, low to high, without the capo |
| `capo` | Real fret the capo sits on. Frets in the tab and in `fix` are counted from it: the capo is 0 |
| `sync` | Seconds to add to the sound's time to find the matching picture. Negative: the picture runs ahead. Leave out to measure it automatically |
| `drop` / `keep` | Remove a note / bring back a "ghost" |
| `add` | A missing note: start `t`, end `off`, pitch `p`. Added notes get ids 10000, 10001, ... in the order listed |
| `fix` | Note id to `string/fret`; string 1 is the high E. The pitch must match, which catches typos |
| `time` | Any `n/4`, or `6/8`, `9/8`, `12/8` (counted in dotted quarters) |
| `downbeats` | Every bar line and the end of the last bar. Each snaps to a note within 0.09 s. Notes before the first become bar 0, a pickup |
| `meters` | Bars with a different time signature |
| `rubato` | Lets beats inside a bar stretch; also hides the metronome mark |
| `rhythm` | Overrides a bar. One part per beat: `subdivision:slots`. `4:0,3` is a dotted eighth and a sixteenth, `3:0,1,2` a triplet. Slots must add up to the notes and chords in the bar |
| `chords` | Attached to the nearest thing played, within 0.2 s. `C`, `Cm7`, `Cmaj9`, `C7b9`, `C13sus4`, `Cm7b5`, `C/E`, ... Put it in parentheses when it is only implied |
| `marks` | On the note arrived at: `H` hammer-on, `P` pull-off, `S` slide; also `B1/2`, `B1`, `B2` bends, `V` vibrato, `M` palm mute, `N` natural harmonic |
| `grace` | Drawn small before the next note. Very quick single notes on the same string are found automatically; `not_grace` undoes that |
| `rolls` | Time spans to join into one rolled chord. Quick bass-to-treble spreads over three or more strings are found automatically |
| `sections`, `text` | By bar number: a boxed label, and italic text |
| `tempo` | Replaces the automatic metronome mark |

## Natural harmonics

The transcriber reports the sounding pitch. For a harmonic at frets 12, 7 or 5, `fix` needs a fret with that pitch on that string (12, 19 or 24), and `N` draws it in angle brackets.

## When something looks wrong

| Symptom | Likely cause |
|---|---|
| Every circle is one fret off | `end_fret` is miscounted in `neck.json` |
| Circles fit in one camera angle only | That angle needs its own reference |
| Positions right but early or late | Set `sync` |
| Notes below the lowest open string | Dropped tuning: set `tuning` |
| All positions a constant distance too high | A capo |
| "Unsure rhythm" in every bar | Downbeats shifted by a beat, or tempo off by a factor of two |
| Many notes while the hand is still | Backing track: rerun with `--backing` and drop them |
