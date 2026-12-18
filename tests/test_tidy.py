"""The musical tidy-up and the neural network's chord labels."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chords import _beats_from_segments, parse_harte, tidy  # noqa: E402

G, D, Em, C = (7, "", None), (2, "", None), (4, "m", None), (0, "", None)
G_B = (7, "", 11)


def test_parse_harte():
    assert parse_harte("D:maj/3") == (2, "", 6)
    assert parse_harte("A:min7") == (9, "m7", None)
    assert parse_harte("C:sus4(b7)") == (0, "7sus4", None)
    assert parse_harte("Bb:hdim7") == (10, "m7b5", None)
    assert parse_harte("E:maj9") == (4, "maj7", None)
    assert parse_harte("N") is None and parse_harte("X") is None


def test_one_beat_flicker_removed():
    labels = [G] * 4 + [Em] + [G] * 3 + [D] * 4
    out = tidy(labels, np.ones(len(labels)))
    assert out == [G] * 8 + [D] * 4


def test_bass_walk_keeps_main_chord():
    labels = [G] * 3 + [G_B] + [C] * 4
    out = tidy(labels, np.ones(len(labels)))
    assert out[:4] == [G] * 4 and out[4:] == [C] * 4


def test_unsure_offbeat_change_moves_to_half_bar():
    # D really starts on beat 5 (a bar line) but the network put it a beat late
    labels = [G] * 4 + [C] * 4 + [G] + [D] * 7
    conf = np.ones(len(labels))
    conf[8] = 0.55  # that beat was half G, half D
    out = tidy(labels, conf)
    assert out[8] == D and out[:8] == [G] * 4 + [C] * 4


def test_confident_offbeat_change_is_kept():
    labels = [G] * 4 + [C] * 4 + [G] * 3 + [D] * 5
    out = tidy(labels, np.ones(len(labels)))
    assert out == labels


def test_beats_from_segments():
    segs = [(0.0, 1.2, G), (1.2, 4.0, D)]
    labels, conf = _beats_from_segments(segs, np.array([0.0, 1.0, 2.0, 3.0, 4.0]))
    assert labels == [G, D, D, D]
    assert abs(conf[1] - 0.8) < 1e-6
