"""Synthesize a song with a known structure and check the section finder labels it."""
import os
import sys
import tempfile

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chords import SR, analyze  # noqa: E402
from structure import assign_words, find_sections  # noqa: E402

NOTE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
SHAPE = {"": (0, 4, 7), "m": (0, 3, 7)}
BPM = 90
BEAT = int(SR * 60 / BPM)

VERSE = [("G", ""), ("D", ""), ("E", "m"), ("C", "")] * 2
CHORUS = [("C", ""), ("G", ""), ("D", ""), ("E", "m")] * 2
BRIDGE = [("A", "m"), ("C", ""), ("D", ""), ("D", "")] * 2
# (name, bars, loudness, brightness, sung?)
LAYOUT = [("Intro", [("G", ""), ("C", "")] * 2, 0.35, 2, False),
          ("Verse 1", VERSE, 0.5, 3, True), ("Chorus", CHORUS, 1.0, 7, True),
          ("Verse 2", VERSE, 0.5, 3, True), ("Chorus", CHORUS, 1.0, 7, True),
          ("Bridge", BRIDGE, 0.75, 5, True), ("Chorus", CHORUS, 1.0, 7, True),
          ("Outro", [("G", ""), ("C", "")] * 2, 0.35, 2, False)]


def tone(f, n, harmonics, rng):
    t = np.arange(n) / SR
    s = sum(np.sin(2 * np.pi * f * h * t + rng.uniform(0, 6)) / h for h in range(1, harmonics + 1))
    return s * np.minimum(1, t / 0.02) * np.exp(-t * 0.6)


def render():
    rng = np.random.default_rng(1)
    audio, words, t = [], [], 0.0
    for name, bars, loud, bright, sung in LAYOUT:
        for root, q in bars:
            n = BEAT * 4
            r = NOTE[root]
            bar = np.zeros(n)
            for iv in SHAPE[q]:
                pc = (r + iv) % 12
                bar += tone(196 * 2 ** (((pc - 7) % 12) / 12), n, bright, rng)
                if bright > 5:
                    bar += 0.6 * tone(392 * 2 ** (((pc - 7) % 12) / 12), n, bright, rng)
            for k in range(4):
                s = k * BEAT
                bar[s:s + BEAT] += 1.2 * tone(55 * 2 ** (((r - 9) % 12) / 12), BEAT, 3, rng)
                kick = np.sin(2 * np.pi * 60 * np.arange(1800) / SR) * np.exp(-np.arange(1800) / 300)
                bar[s:s + 1800] += 2 * kick
                if bright > 5:  # hi-hats in the loud parts
                    hh = s + BEAT // 2
                    bar[hh:hh + 600] += 0.3 * rng.standard_normal(600) * np.exp(-np.arange(600) / 80)
                if sung:
                    bt = t + 1.0 + (k * BEAT) / SR
                    words.append({"start": bt + 0.05, "end": bt + 0.4, "text": f"{name.split()[0].lower()}"})
            audio.append(bar * loud)
            t += n / SR
    y = np.concatenate([np.zeros(SR)] + audio + [np.zeros(SR)])
    return y / np.abs(y).max() * 0.8, words


def run(with_words=True):
    y, words = render()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "song.wav")
        sf.write(path, y, SR)
        res = analyze(path)
    secs = find_sections(res, res.pop("_features"), words if with_words else None)
    return res, secs, words


def test_structure():
    res, secs, words = run()
    got = [s["label"] for s in secs]
    print("with lyrics:", [(s["label"], s["bar"]) for s in secs])
    assert got == ["Intro", "Verse 1", "Chorus", "Verse 2", "Chorus", "Bridge", "Chorus", "Outro"], got
    per_beat = assign_words(res["beats"], res["duration"], words)
    assert sum(1 for w in per_beat if w) >= len(words) * 0.9


if __name__ == "__main__":
    test_structure()
    res, secs, _ = run(with_words=False)
    print("without lyrics:", [(s["label"], s["bar"]) for s in secs])
    print("OK")
