# Chord Finder

Paste a link to a song and get its chords as a bar-by-bar chart that follows the music as it plays.

**What you can paste**

| Input | What happens |
|---|---|
| YouTube / YouTube Music, SoundCloud, Bandcamp, Vimeo, Facebook… | Audio is downloaded with yt-dlp |
| Spotify, Apple Music, Deezer, Tidal | These can't be downloaded (DRM). The app reads the title and artist, then analyses the top YouTube match |
| OneDrive / SharePoint, Google Drive, Dropbox share links | Downloaded directly. The file must be shared as "Anyone with the link" |
| Direct `.mp3` / `.wav` / `.m4a` … link | Downloaded directly |
| A song name, e.g. `Way Maker Leeland` | Searched on YouTube |
| A file on your computer | Use **Upload file** |

**What you get:** key, tempo, a chord chart in 4/4 bars (including slash chords like `D/F#` and 7ths), playback with the current
beat highlighted, transpose ±11, capo with an "easiest capo" suggestion, a "Simple chords" switch (drops 7ths and slash
bass notes), and **Copy chart** for pasting into a doc or chat.

## Run it

You need **Python 3.10+** and **ffmpeg**.

- Windows: `winget install Python.Python.3.12` and `winget install Gyan.FFmpeg`
- Mac: `brew install python ffmpeg`

Then, in this folder:

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

```bash
pip install -r requirements.txt
```

```bash
python app.py
```

Open <http://localhost:8000>.

**Use it from your phone on the same Wi-Fi:** start it with `HOST=0.0.0.0 python app.py`
(Windows PowerShell: `$env:HOST="0.0.0.0"; python app.py`), then open `http://<your-computer's-IP>:8000` on the phone.

**If YouTube links stop working,** update the downloader: `pip install -U yt-dlp`. YouTube changes often.

## How it works

`sources.py` turns the link into an audio file, and ffmpeg converts it. `chords.py` then does the following:

1. Removes drums and transients (harmonic/percussive separation).
2. Tracks the beat and measures, for every beat, how strongly each of the 12 notes is sounding (a "chroma" profile).
3. Compares each beat against 96 chord templates (12 roots × major, minor, 7, maj7, m7, sus2, sus4, dim).
4. Detects the key and slightly favours chords that belong to it.
5. Smooths the result with a hidden Markov model, so chords don't flicker beat to beat.
6. Checks the bass register for slash chords, and guesses where bar 1 falls.

`tests/test_engine.py` synthesises a song with known chords and checks that the engine gets every one right:
`python tests/test_engine.py`.

## Accuracy: what to expect

Automatic chord detection is good, not perfect. Expect the main progression to be right most of the time. Usually it is
close enough to play along with and then fix by ear. It struggles with:

- busy arrangements, heavy distortion, or long ambient pads
- chords that share most of their notes (`Em7` vs `G6`, `Cmaj7` vs `Em/C`)
- songs that aren't in 4/4 (the bar lines will be off, though the chords themselves are still fine)
- live recordings tuned well away from standard pitch

For worship songs, licensed chord charts (for example from CCLI SongSelect) are the reference. This tool is best for
songs without a chart, for checking the key of a particular recording, or for quickly learning a new arrangement.

**Ways to improve accuracy later:**
- Separate the instruments first with [Demucs](https://github.com/adefossez/demucs), then analyse everything except
  vocals and drums.
- Swap the template matcher for a trained model (for example a CNN/CRF or transformer chord recogniser). `chords.analyze()`
  is the only function the rest of the app calls, so a new engine can drop in.

## Notes

- Downloading from YouTube is against YouTube's Terms of Service. Use this for personal practice and rehearsal, and
  respect the artists' copyright when sharing charts.
- Downloaded audio is kept in your temp folder for 6 hours (so playback works), then deleted.
- Songs longer than 15 minutes are cut off at 15 minutes.
