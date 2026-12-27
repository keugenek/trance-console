# Trance console

Play trance, house, acid and melodic techno without knowing music. The whole track is a live program in [Strudel](https://codeberg.org/uzu/strudel) pattern code: change it by playing, drawing or typing.

**[Play it in your browser](https://keugenek.github.io/trance-console/)**

![The console: pads, knobs, keys, melody roll, step grid and program](screenshot.png)

| Folder | What it is |
|---|---|
| `dist/trance-console.html` | The player. Open it in Chrome or Edge. |
| `player/` | Its source and sound kit |
| `harness/` | Renders full tracks, scores them and searches for better ones |
| `sampler/` | Makes new sounds from a text prompt, on your own computer |
| `examples/` | A track to paste into [strudel.cc](https://strudel.cc) |

## Play

Open the [online player](https://keugenek.github.io/trance-console/), or `dist/trance-console.html`, and press Play. It needs internet to load Strudel.

- **Pads** switch layers. **Drop** builds for four bars, then brings everything in.
- **Keys** are corrected to notes that fit the current chord and land on the beat.
- **Melody** and **Rhythm** grids rewrite the program. In the program, Ctrl+Enter updates while it plays.
- Drop audio files on the page, or on a pad, to use your own sounds. They last until you reload.

**MIDI controller:** press Connect Akai, then Teach pads and knobs. If the browser blocks MIDI on a local file, run `python -m http.server` in `dist` and open `http://localhost:8000/trance-console.html`. Written for an Akai MPK Mini Plus; so far tested only with simulated MIDI messages.

```js
bass: n("<0 -2 2 -1>").scale("A1:minor").struct("~ x x x ~ x x x ~ x x x ~ x x x").s("sub")
lead: n("<[4 ~ 4 2 ~ 4 7@2] [5 ~ 5 4 ~ 2 0@2] [4 ~ 4 2 ~ 4 9@2] [8 ~ 7 6 ~ 4 6@2]>").scale("A4:minor").s("supersaw")
```

The names `kick clap hats bass chords arp lead` belong to the pads. Programs are interpreted, not passed to `eval`, so pasted code can only call pattern functions. `samples()` and custom functions with a block body are not supported.

## Change it

Edit `player/player.src.html` or the files in `player/kit`, then:

```
python player/build.py
python tests/test_player.py
```

## Harness

```
pip install playwright numpy && playwright install chromium
python harness/harness.py --style trance --first 8 --rounds 3 --each 5
```

It renders 32 bars, measures tonal balance, drop lift, punch and melody shape, rejects clipping and dead sections, then mutates the best. A high score means "not broken", not "good": the targets are a starting guess. `--ref track.wav` (16-bit) takes the tonal target from a track you like.

## Sample generator

On Windows run `sampler/setup.bat` once, then `sampler/start.bat`. On Linux or macOS run `sampler/setup.sh`. It needs Python and Git, downloads about 4 GB of models on first use, and runs on the CPU. So far tested only on Linux.

It renders many versions of a prompt with Stable Audio 3 Medium, trims or cuts them to exact bars, tunes them, ranks them and keeps the best eight. Keep and Bin teach it your taste.

## Licence

AGPL-3.0-or-later, because the player builds on Strudel. Stable Audio 3 is not included; it is downloaded under the [Stability AI Community License](https://stability.ai/license). The sounds in `player/kit` were generated with it.
