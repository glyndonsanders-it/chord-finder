"""Synthesize a song with known chords and check the engine finds them."""
import os
import sys
import tempfile

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chords import SR, analyze  # noqa: E402

NOTE = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11}
SHAPES = {"": (0, 4, 7), "m": (0, 3, 7), "m7": (0, 3, 7, 10)}

# (root, quality, bass or None, beats)
PROGRESSION = [("G", "", None, 4), ("D", "", "F#", 4), ("E", "m", None, 4), ("C", "", None, 4)] * 2 + \
              [("A", "m7", None, 4), ("D", "", None, 4), ("G", "", None, 8)]
BPM = 76


def tone(freq, n, rng):
    t = np.arange(n) / SR
    sig = sum(np.sin(2 * np.pi * freq * h * t + rng.uniform(0, 6)) / h ** 1.5 for h in range(1, 6))
    env = np.minimum(1, t / 0.02) * np.exp(-t * 0.8)
    return sig * env


def render():
    rng = np.random.default_rng(0)
    beat = int(SR * 60 / BPM)
    out = []
    for root, q, bass, beats in PROGRESSION:
        n = beat * beats
        r = NOTE[root]
        seg = np.zeros(n)
        for iv in SHAPES[q]:
            seg += tone(220 * 2 ** (((r + iv) % 12 - 9) / 12 + (1 if (r + iv) % 12 < 4 else 0)), n, rng)
        b = NOTE[bass] if bass else r
        bass_f = 55 * 2 ** (((b - 9) % 12) / 12)
        for k in range(beats):  # bass note + a kick drum on every beat
            s = k * beat
            seg[s:s + beat] += 1.5 * tone(bass_f, beat, rng)
            kick = np.sin(2 * np.pi * 60 * np.arange(2000) / SR) * np.exp(-np.arange(2000) / 300)
            seg[s:s + 2000] += 2 * kick
        out.append(seg)
    y = np.concatenate([np.zeros(SR)] + out + [np.zeros(SR)])
    return y / np.abs(y).max() * 0.8


def test_progression():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "song.wav")
        sf.write(path, render(), SR)
        res = analyze(path)
    got = [s["label"] for s in res["segments"] if s["label"] != "N" and s["beats"] >= 2]
    print("key:", res["key"]["name"], "tempo:", res["tempo"])
    print("segments:", [(s["label"], s["beats"]) for s in res["segments"]])
    expected = ["G", "D/F#", "Em", "C", "G", "D/F#", "Em", "C", "Am7", "D", "G"]
    print("expected:", expected)
    print("got:     ", got)
    assert res["key"]["name"] == "G major"
    assert got == expected


if __name__ == "__main__":
    test_progression()
    print("OK")
