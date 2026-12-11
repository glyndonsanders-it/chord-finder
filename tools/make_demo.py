"""Build the demo song used by the product tour and the /demo page.

An original short song (made-up chords and words) is synthesised, run through the real chord engine,
and saved as static/demo.json and static/demo.mp3.  Run from the project folder:  python tools/make_demo.py
"""
import json
import os
import subprocess
import sys
import tempfile

import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]
import chords  # noqa: E402
from test_jazz import BPM, render  # noqa: E402

# (root, quality, bass, beats): G major worship-style song with a passing chord, a b7 and a secondary dominant
INTRO = [("G", "", None, 4), ("D", "", "F#", 4), ("E", "m7", None, 4), ("C", "add9", None, 4)]
VERSE = [("G", "", None, 4), ("D", "", "F#", 4), ("E", "m7", None, 4), ("C", "", None, 4),
         ("G", "", None, 4), ("D", "", None, 4), ("C", "", None, 2), ("F", "", None, 2), ("D", "7sus4", None, 4)]
CHORUS = [("C", "", None, 4), ("G", "", "B", 4), ("A", "m7", None, 2), ("E", "7", None, 2), ("D", "", None, 4),
          ("C", "", None, 2), ("Db", "dim7", None, 2), ("G", "", "D", 2), ("E", "m7", None, 2),
          ("A", "m7", None, 2), ("D", "7", None, 2), ("G", "", None, 4)]
SECTIONS = [("Intro", INTRO), ("Verse 1", VERSE), ("Chorus", CHORUS)]
WORDS = {  # one line per bar
    "Verse 1": ["Morning light is", "breaking through the", "window of my", "room,",
                "every quiet", "shadow fades a-", "way and I", "sing a brand new", "tune"],
    "Chorus": ["Lift it up,", "lift it up, let the", "music fill", "the air,",
               "find the chords and", "play along, there's a", "song for", "every-", "where"],
}


def main():
    prog = [c for _, part in SECTIONS for c in part]
    y = render(prog, noise=0.01)
    out = os.path.join(ROOT, "static")
    with tempfile.TemporaryDirectory() as d:
        wav = os.path.join(d, "demo.wav")
        sf.write(wav, y, chords.SR)
        res = chords.analyze(wav)
        import imageio_ffmpeg
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", wav, "-ac", "2",
                        "-b:a", "128k", os.path.join(out, "demo.mp3")], check=True)
    res.pop("_features")

    # sections and words from the known song structure (bar starts in seconds)
    beat = 60 / BPM
    times = [b["time"] for b in res["beats"]]
    nearest = lambda t: min(range(len(times)), key=lambda i: abs(times[i] - t))  # noqa: E731
    lyrics = [""] * len(times)
    sections, pos = [], 2 * beat
    for name, part in SECTIONS:
        sections.append({"label": name, "beat_start": nearest(pos)})
        bars = [pos + k * 4 * beat for k in range(int(sum(c[3] for c in part) // 4))]
        for t, line in zip(bars, WORDS.get(name, [])):
            lyrics[nearest(t)] = line
        pos += sum(c[3] for c in part) * beat
    res.update(title="Demo song: Morning Light", source="Chord Finder demo (an original song made for this tour)",
               sections=sections, lyrics=lyrics, lyrics_language="en", audio_url="/demo.mp3", video_url=None,
               note="This is a demo song. Paste a link or a song name above to find the chords of your own songs.")
    with open(os.path.join(out, "demo.json"), "w") as f:
        json.dump(res, f)
    print("key", res["key"]["name"], "tempo", res["tempo"], "chords", res["chords_used"])
    print(len(res["beats"]), "beats")


if __name__ == "__main__":
    main()
