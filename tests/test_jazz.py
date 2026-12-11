"""Gospel / jazz test: extended chords, passing chords, b7 and borrowed chords, a half-beat passing chord.

A synthetic piano-and-bass track is rendered with known chords, and the engine must name them
beat by beat. Run directly to see a side-by-side listing.
"""
import os
import sys
import tempfile

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chords import QUALITIES, SR, analyze, chord_name, key_names  # noqa: E402

NOTE = {"C": 0, "Db": 1, "D": 2, "Eb": 3, "E": 4, "F": 5, "Gb": 6, "F#": 6, "G": 7, "Ab": 8, "A": 9, "Bb": 10, "B": 11}
BPM = 80

# (root, quality, bass or None, beats). Halves (0.5) are passing chords on the "and".
PROGRESSIONS = {
    "gospel in C": [
        ("C", "maj7", None, 4), ("C", "", "E", 2), ("F", "6", None, 2),
        ("F#", "dim7", None, 2), ("C", "", "G", 1), ("A", "7", None, 1),
        ("D", "m9", None, 2), ("G", "13", None, 2),
        ("C", "6/9", None, 2), ("Bb", "9", None, 2),
        ("F", "maj7", None, 2), ("F", "m6", None, 2),
        ("E", "m7", None, 2), ("A", "7b9", None, 2),
        ("D", "m7", None, 2), ("G", "9sus4", None, 1.5), ("G", "7", None, 0.5),
        ("C", "add9", None, 2), ("E", "7#9", None, 2),
        ("A", "m7", None, 2), ("D", "9", None, 2),
        ("Ab", "maj7", None, 2), ("Bb", "7", None, 2),
        ("C", "maj7", None, 4),
    ],
    "praise in Eb": [
        ("Eb", "", None, 2), ("Eb", "", "G", 2), ("Ab", "", None, 2), ("A", "dim7", None, 2),
        ("Eb", "", "Bb", 2), ("C", "m7", None, 2), ("F", "m7", None, 2), ("Bb", "7sus4", None, 2),
        ("Eb", "", None, 1.5), ("E", "dim7", None, 0.5), ("F", "m7", None, 2), ("G", "7", None, 2),
        ("C", "m", None, 2), ("Db", "", None, 2), ("Ab", "", "C", 2), ("Bb", "", None, 2),
        ("Eb", "sus4", None, 2), ("Eb", "", None, 2),
    ],
    "jazz in F": [
        ("G", "m7", None, 2), ("C", "7", None, 2), ("F", "maj7", None, 2), ("D", "7b9", None, 2),
        ("G", "m9", None, 2), ("C", "13", None, 2), ("A", "m7b5", None, 2), ("D", "7#9", None, 2),
        ("G", "m7", None, 2), ("Db", "7", None, 2), ("F", "6", None, 2), ("B", "dim7", None, 2),
        ("C", "7sus4", None, 2), ("C", "7", None, 2), ("F", "maj9", None, 4),
    ],
}


def tone(freq, n, rng, decay=0.9):
    t = np.arange(n) / SR
    sig = sum(np.sin(2 * np.pi * freq * h * t + rng.uniform(0, 6)) / h ** 1.6 for h in range(1, 6))
    return sig * np.minimum(1, t / 0.01) * np.exp(-t * decay)


def hz(midi):
    return 440 * 2 ** ((midi - 69) / 12)


def voicing(root, quality):
    """Close voicing between E3 and E5, root on top of the left hand as a piano player would."""
    pcs = [(root + iv) % 12 for iv in QUALITIES[quality][0]]
    return [52 + (pc - 4) % 12 for pc in pcs]


def render(prog, kick=True, noise=0.0):
    rng = np.random.default_rng(1)
    beat = SR * 60 / BPM
    total = sum(p[3] for p in prog)
    y = np.zeros(int(beat * (total + 4)) + SR)
    pos = beat * 2
    for root, q, bass, beats in prog:
        r, n = NOTE[root], int(beat * beats)
        s = int(pos)
        for m in voicing(r, q):
            y[s:s + n] += 0.5 * tone(hz(m), n, rng)
        b = NOTE[bass] if bass else r
        y[s:s + n] += 1.2 * tone(hz(36 + b), n, rng, decay=0.5)
        pos += beat * beats
    if kick:
        k = np.sin(2 * np.pi * 55 * np.arange(1500) / SR) * np.exp(-np.arange(1500) / 250)
        for i in range(int(total + 4)):
            s = int(beat * (i + 2))
            y[s:s + 1500] += 1.5 * k[: len(y[s:s + 1500])]
    y += noise * np.abs(y).max() * rng.standard_normal(len(y))
    return y / np.abs(y).max() * 0.8


def expected_halves(prog, names):
    out = []
    for root, q, bass, beats in prog:
        out += [(chord_name(NOTE[root], q, NOTE[bass] if bass else None, names), NOTE[root])] * int(beats * 2)
    return out


def detected_halves(res, n):
    """What the engine says is sounding at each half beat of the song."""
    beat = 60 / BPM
    out = []
    for k in range(n):
        t = 2 * beat + (k + 0.5) * beat / 2
        lab = ("N", None)
        for b in res["beats"]:
            if b["time"] <= t + 0.06:
                lab = (b["label"], b["root"])
                if b.get("split") and t >= b["split"]["time"] - 0.06:
                    lab = (b["split"]["label"], b["split"]["root"])
        out.append(lab)
    return out


def score(name, noise=0.0):
    prog = PROGRESSIONS[name]
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "song.wav")
        sf.write(path, render(prog, noise=noise), SR)
        res = analyze(path)
    exp = expected_halves(prog, key_names(res["key"]["tonic"], res["key"]["mode"]))
    got = detected_halves(res, len(exp))
    hits = sum(e[0] == g[0] for e, g in zip(exp, got))
    roots = sum(e[1] == g[1] for e, g in zip(exp, got))
    return res, exp, got, hits / len(exp), roots / len(exp)


def _check(name, min_exact, noise=0.0):
    res, exp, got, exact, root = score(name, noise)
    print(name, f"noise {noise}", "key:", res["key"]["name"], "tempo:", res["tempo"], f"exact {exact:.0%} root {root:.0%}")
    for i in range(0, len(exp), 8):
        print("  expected:", " ".join(f"{x[0]:9}" for x in exp[i:i + 8]))
        print("  got:     ", " ".join(f"{x[0]:9}" for x in got[i:i + 8]))
    assert root >= 0.9
    assert exact >= min_exact


def test_gospel():
    _check("gospel in C", 0.85)


def test_jazz():
    _check("jazz in F", 0.85)


def test_praise_with_noise():
    _check("praise in Eb", 0.85, noise=0.05)


if __name__ == "__main__":
    for n in PROGRESSIONS:
        for nz in (0.0, 0.05):
            try:
                _check(n, 0, nz)
            except AssertionError:
                print("   ^ below the bar")
