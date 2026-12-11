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

**What you get:** key, tempo and a bar-by-bar chart, four bars per line, one `/` per beat:

```
| E / / / | A / B / | E/G# / / / | C#m / / / |
```

- **Bars and measures:** measure numbers, time signature (4/4, 3/4, 6/8, 2/4), a pickup line for beats before bar 1,
  and ◀ ▶ "Bar start" buttons to move the bar lines if bar 1 was guessed a beat off.
- **Nashville numbers:** switch Chords to Nashville to get `| 1 / / / | 4 / 5 / | 1/3 / / / | 6m / / / |`.
  "1 =" sets the key the numbers count from (useful for minor-key songs, or if the key was detected wrong).
  Minor chords are written `6m`, diminished `7°`, and chords outside the key `b7`, `#4` etc.
- **Download PDF** (A4 or Letter): title, key, tempo, time signature and capo or Nashville key at the top, then the chart
  with measure numbers, an extra gap every 16 bars, and a final double bar line.
- **Sections:** Intro, Verse 1/2, Pre-Chorus, Chorus, Bridge, Instrumental and Outro headings, found from where the
  music repeats and where the singing starts and stops. Tick **Edit sections** to rename, add or remove headings.
- **Lyrics:** the sung words are written out by [Whisper](https://github.com/SYSTRAN/faster-whisper), running on your
  computer, and shown under the bars they're sung in (on screen, in the PDF and in the copied text). The first time,
  it downloads a speech model (about 460 MB). Untick **Lyrics** before analysing to skip it and go faster.
  Song lyrics are copyrighted: use these for your own practice, and your church's CCLI licence when sharing charts.
- **Plays along with the video:** YouTube links play the real video in the page, uploaded videos (.mp4/.mov/.webm)
  play as video, and everything else plays as audio. A strip above the chart scrolls the chords past a playhead and
  shows **Now / Next** (with a beat countdown), the current section and the lyrics. It stays pinned at the top while
  you scroll.
- Playback with the current beat highlighted, transpose ±11, capo with an "easiest capo" suggestion, "Simple chords"
  (drops 7ths and slash bass notes), and **Copy chart as text** in the same `| E / / / |` format.

## Guided tour and demo

The first time someone opens Chord Finder, a short guided tour walks through everything on the page, using a demo
song. Take it again any time from **⚙ Settings → Take the tour**. The demo is at
[localhost:8000/demo](http://localhost:8000/demo): a ready-made chart with the tour, no link or upload needed.
Settings → **Copy the demo link** copies it to send to someone who has Chord Finder installed.
The demo song is an original made for the tour; rebuild it with `python tools/make_demo.py`.

## Easiest way on a Mac (install once)

**One line, nothing to unzip:** open Terminal (⌘ Space, type "Terminal"), paste this and press Return:

```bash
curl -fsSL https://raw.githubusercontent.com/glyndonsanders-it/chord-finder/main/install.sh | bash
```

(This needs the GitHub repository to be public.) Or install from the ZIP:

1. Download the ZIP from GitHub and double-click it to unzip.
2. Double-click **Install Chord Finder.command** in the unzipped folder.
   - If the Mac says it can't check the file for malicious software: open **System Settings → Privacy & Security**,
     scroll down, click **Open Anyway** next to "Install Chord Finder.command", then double-click it again.
3. It creates a **Chord Finder** folder in your home folder and a **Chord Finder** app in Applications, opens the
   folder, and starts the app. The first start downloads Python and the app's libraries (a few minutes).
4. You can now delete the ZIP and the unzipped folder.

From then on, start it from **Launchpad** or **Spotlight** (⌘ Space, type "Chord Finder"), or drag the app to the
Dock. A Terminal window opens; keep it open while you use the app, close it to stop. Each time it starts, it checks
GitHub for a newer version and updates itself (this needs the repository to be public, and is skipped when offline).
You don't need to install Python, Homebrew or ffmpeg yourself.

## Run it (any computer)

You need **Python 3.10+**. ffmpeg is optional: a bundled copy is used if it isn't installed.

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

`sources.py` turns the link into an audio file, ffmpeg converts it, `lyrics.py` writes out the words,
`structure.py` finds the sections and `chart_pdf.py` lays out the PDF.
To find the chords, `chords.py` does the following:

1. Removes drums and transients (harmonic/percussive separation).
2. Tracks the beat, then splits every beat in half, so chords that land on the "and" and quick passing chords are
   heard at their real time.
3. Works out which notes are sounding in the chord register and in the bass, and removes piano and bass overtones
   (a low G's overtones otherwise sound like a B and a D, which turns a plain G into Gmaj7).
4. Scores every half beat against 26 chord types on all 12 roots: major, minor, 7, maj7, m7, 6, m6, add9, 6/9, 9, maj9,
   m9, m11, 13, 7b9, 7#9, 7#5, aug, dim, dim7, m7b5, m(maj7), sus2, sus4, 7sus4 and 9sus4. The bass note picks the
   root, which is what tells Am7 from C6.
5. Detects the key (from the notes, then again from the chords found) and weights chord changes by how common they are
   in gospel, jazz and worship: diatonic chords, secondary dominants (A7 in C), b7, b6 and b3 chords (Bb, Ab, Eb in C),
   the iv chord (Fm), passing diminished chords (C#dim7, F#dim7) and tritone substitutes (Db7).
6. Finds the most likely chord sequence (Viterbi), with changes more likely on the beat than between beats.
7. Names slash chords beat by beat from the bass (C/E, Ab/C ...), and guesses where bar 1 falls.

A chord that sounds only on the second half of a beat is shown in the same beat: `| Eb (/ Edim7) Fm7 / |`.

On the page, **Detail** picks how much colour to show: Simple (C, Am, G), Standard (adds 7ths, sus and dim; the default)
or Full jazz (9, 11, 13 and altered chords). **Bass notes** adds slash chords like C/E (off by default, so the chart
shows what the piano or guitar plays). **Half speed** joins every two beats into one, for slow songs whose beat was
detected at double speed.

`tests/test_engine.py` synthesises a song with known chords and checks that the engine gets every one right,
`tests/test_jazz.py` does the same for gospel, jazz and praise progressions full of extended and passing chords (with
and without background noise), and `tests/test_structure.py` checks the sections: `python -m pytest tests`.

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
