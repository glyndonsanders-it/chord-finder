"""Chord recognition engine.

Pipeline:
  1. Load audio, split off the harmonic part (drums and transients removed).
  2. Track the beats, then build a 12-note "chroma" profile for every beat
     (how strongly each of C, C#, D ... B is sounding).
  3. Compare each beat's profile to templates for 96 chords
     (12 roots x major, minor, 7, maj7, m7, sus2, sus4, dim).
  4. Detect the song's key and favour chords that belong to it.
  5. Smooth the result with an HMM (Viterbi), so chords don't flicker.
  6. Look at the bass register to spot slash chords (G/B, C/E ...).
  7. Guess where bar 1 starts (assumes 4/4).
"""
from __future__ import annotations

from typing import Callable, Optional

import librosa
import numpy as np

SR = 22050
HOP = 512
BINS_PER_OCTAVE = 36

SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
FLAT_MAJOR_KEYS = {5, 10, 3, 8, 1, 6}  # F Bb Eb Ab Db Gb (and their relative minors)

# quality -> (intervals above the root, template weights, prior)
# The prior gently prefers plain triads over extended chords.
QUALITIES: dict[str, tuple[tuple[int, ...], tuple[float, ...], float]] = {
    "":     ((0, 4, 7),     (1.0, 0.9, 0.8),       1.00),
    "m":    ((0, 3, 7),     (1.0, 0.9, 0.8),       1.00),
    "7":    ((0, 4, 7, 10), (1.0, 0.9, 0.8, 0.6),  0.945),
    "maj7": ((0, 4, 7, 11), (1.0, 0.9, 0.8, 0.6),  0.945),
    "m7":   ((0, 3, 7, 10), (1.0, 0.9, 0.8, 0.6),  0.945),
    "sus2": ((0, 2, 7),     (1.0, 0.85, 0.8),      0.955),
    "sus4": ((0, 5, 7),     (1.0, 0.85, 0.8),      0.955),
    "dim":  ((0, 3, 6),     (1.0, 0.9, 0.8),       0.93),
}

# Krumhansl-Schmuckler key profiles
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

BETA = 25.0          # how sharply similarity turns into probability
P_SELF = 0.6         # HMM: chance a chord carries on to the next beat
OFF_KEY_PENALTY = 0.02


def _build_chords():
    """Return list of (root, quality) and the matching unit-length templates."""
    chords, templates = [], []
    for root in range(12):
        for q, (intervals, weights, _) in QUALITIES.items():
            t = np.zeros(12)
            for iv, w in zip(intervals, weights):
                t[(root + iv) % 12] = w
            chords.append((root, q))
            templates.append(t / np.linalg.norm(t))
    return chords, np.array(templates)


CHORDS, TEMPLATES = _build_chords()
PRIORS = np.array([QUALITIES[q][2] for _, q in CHORDS])


def chord_name(root: Optional[int], quality: str = "", bass: Optional[int] = None,
               flats: bool = False) -> str:
    if root is None:
        return "N"
    names = FLAT if flats else SHARP
    s = names[root] + quality
    if bass is not None and bass != root:
        s += "/" + names[bass]
    return s


def detect_key(chroma_mean: np.ndarray) -> tuple[int, str, float]:
    best = (0, "major", -2.0)
    for mode, profile in (("major", MAJOR_PROFILE), ("minor", MINOR_PROFILE)):
        for tonic in range(12):
            r = np.corrcoef(chroma_mean, np.roll(profile, tonic))[0, 1]
            if r > best[2]:
                best = (tonic, mode, float(r))
    return best


def key_scale(tonic: int, mode: str) -> set[int]:
    steps = (0, 2, 4, 5, 7, 9, 11) if mode == "major" else (0, 2, 3, 5, 7, 8, 10, 11)
    return {(tonic + s) % 12 for s in steps}


def _beat_grid(y: np.ndarray, n_frames: int) -> tuple[float, np.ndarray]:
    tempo, beats = librosa.beat.beat_track(y=y, sr=SR, hop_length=HOP, trim=False)
    tempo = float(np.atleast_1d(tempo)[0])
    beats = np.unique(beats[(beats > 0) & (beats < n_frames)])
    if len(beats) < 8:  # no clear pulse (e.g. ambient): fall back to a fixed 0.5 s grid
        step = int(round(0.5 * SR / HOP))
        beats = np.arange(step, n_frames, step)
        tempo = 120.0
    return tempo, beats


def analyze(path: str, progress: Optional[Callable[[str], None]] = None) -> dict:
    say = progress or (lambda _m: None)

    say("Loading audio")
    y, _ = librosa.load(path, sr=SR, mono=True)
    duration = len(y) / SR
    if duration < 5:
        raise ValueError("The audio is shorter than 5 seconds.")

    say("Separating harmony from drums")
    y_harm = librosa.effects.harmonic(y, margin=3.0)

    say("Finding the beat")
    rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
    tempo, beats = _beat_grid(y, len(rms))

    say("Listening for notes")
    tuning = librosa.estimate_tuning(y=y_harm, sr=SR)
    fmin = librosa.note_to_hz("C1")
    C = np.abs(librosa.cqt(y_harm, sr=SR, hop_length=HOP, fmin=fmin, n_bins=7 * BINS_PER_OCTAVE,
                           bins_per_octave=BINS_PER_OCTAVE, tuning=tuning))
    C = np.log1p(10.0 * C)
    chroma = librosa.feature.chroma_cqt(C=C, sr=SR, hop_length=HOP, fmin=fmin,
                                        bins_per_octave=BINS_PER_OCTAVE, norm=None)
    bass = librosa.feature.chroma_cqt(C=C[: 2 * BINS_PER_OCTAVE + BINS_PER_OCTAVE // 2], sr=SR,
                                      hop_length=HOP, fmin=fmin, bins_per_octave=BINS_PER_OCTAVE,
                                      norm=None)
    n = min(chroma.shape[1], len(rms))
    chroma, bass, rms = chroma[:, :n], bass[:, :n], rms[:n]

    # Per-beat features. sync(pad=True) adds [0, b0) at the front; drop it.
    beat_chroma = librosa.util.sync(chroma, beats, aggregate=np.median)[:, 1:]
    beat_bass = librosa.util.sync(bass, beats, aggregate=np.median)[:, 1:]
    beat_rms = librosa.util.sync(rms[np.newaxis, :], beats, aggregate=np.mean)[0, 1:]
    mfcc = librosa.feature.mfcc(y=y, sr=SR, hop_length=HOP, n_mfcc=13)[:, :n]
    beat_mfcc = librosa.util.sync(mfcc, beats, aggregate=np.mean)[:, 1:]
    beat_times = librosa.frames_to_time(beats, sr=SR, hop_length=HOP)
    nb = len(beat_times)

    loud = np.percentile(beat_rms, 95) if nb else 0.0
    silent = beat_rms < 0.08 * loud

    say("Working out the key")
    weights = beat_rms * ~silent
    chroma_mean = (beat_chroma * weights).sum(axis=1)
    tonic, mode, key_conf = detect_key(chroma_mean)
    scale = key_scale(tonic, mode)

    say("Matching chords")
    norm = np.linalg.norm(beat_chroma, axis=0) + 1e-9
    sims = (TEMPLATES @ (beat_chroma / norm)) * PRIORS[:, None]
    off_key = np.array([any((r + iv) % 12 not in scale for iv in QUALITIES[q][0]) for r, q in CHORDS])
    sims -= OFF_KEY_PENALTY * off_key[:, None]

    # Likelihoods for 96 chords + "N" (no chord) state
    lik = np.exp(BETA * (sims - sims.max(axis=0, keepdims=True)))
    n_lik = np.where(silent, 1.0, 1e-4)
    lik[:, silent] *= 1e-3
    lik = np.vstack([lik, n_lik[None, :]])
    lik /= lik.sum(axis=0, keepdims=True)

    n_states = lik.shape[0]
    transition = librosa.sequence.transition_loop(n_states, P_SELF)
    path_ = librosa.sequence.viterbi(lik, transition)

    flats = ((tonic + 3) % 12 if mode == "minor" else tonic) in FLAT_MAJOR_KEYS
    N_STATE = n_states - 1

    # Trim silence ("no chord") at the very start and end
    played = np.flatnonzero(path_ != N_STATE)
    if len(played):
        lo, hi = played[0], played[-1] + 1
        end_time = beat_times[hi] if hi < nb else duration
        path_, beat_times, beat_bass = path_[lo:hi], beat_times[lo:hi], beat_bass[:, lo:hi]
        beat_chroma, beat_mfcc, beat_rms = beat_chroma[:, lo:hi], beat_mfcc[:, lo:hi], beat_rms[lo:hi]
        nb = hi - lo
        duration_end = float(end_time)
    else:
        duration_end = duration

    # Merge beats into segments and look for a bass note that isn't the root
    say("Finishing up")
    segments = []
    i = 0
    while i < nb:
        j = i
        while j + 1 < nb and path_[j + 1] == path_[i]:
            j += 1
        state = int(path_[i])
        root, quality, bass_pc = (None, "", None) if state == N_STATE else (*CHORDS[state], None)
        if root is not None:
            b = beat_bass[:, i:j + 1].mean(axis=1)
            cand = int(np.argmax(b))
            tones = {(root + iv) % 12 for iv in QUALITIES[quality][0][1:]}
            if cand in tones and b[cand] > 1.3 * b[root]:
                bass_pc = cand
        end = beat_times[j + 1] if j + 1 < nb else duration_end
        segments.append({"start": round(float(beat_times[i]), 3), "end": round(float(end), 3),
                         "beat_start": i, "beats": j - i + 1, "root": root, "quality": quality,
                         "bass": bass_pc, "label": chord_name(root, quality, bass_pc, flats)})
        i = j + 1

    # Per-beat chord list (slash bass applied per segment)
    beat_list = []
    for s in segments:
        for k in range(s["beats"]):
            idx = s["beat_start"] + k
            beat_list.append({"time": round(float(beat_times[idx]), 3), "root": s["root"],
                              "quality": s["quality"], "bass": s["bass"], "label": s["label"]})

    # Guess the downbeat: the bar phase on which most chord changes land
    changes = [s["beat_start"] for s in segments[1:] if s["root"] is not None]
    phase = max(range(4), key=lambda p: (sum((c - p) % 4 == 0 for c in changes), -p)) if changes else 0

    used: dict[str, int] = {}
    for s in segments:
        if s["root"] is not None:
            used[s["label"]] = used.get(s["label"], 0) + s["beats"]

    return {
        "duration": round(duration, 2),
        "tempo": round(tempo, 1),
        "key": {"tonic": tonic, "mode": mode, "confidence": round(key_conf, 3),
                "name": f"{(FLAT if flats else SHARP)[tonic]} {mode}"},
        "time_signature": 4,
        "downbeat_offset": phase,
        "beats": beat_list,
        "segments": segments,
        "chords_used": sorted(used, key=used.get, reverse=True),
        # per-beat features for section detection (removed before the result is sent to the browser)
        "_features": {"chroma": beat_chroma, "mfcc": beat_mfcc, "rms": beat_rms},
    }
