"""Chord recognition engine.

Pipeline (the same idea as Logic Pro: split the song into parts first, then read the chords):
  1. Split the song into vocals, drums, bass and other instruments (stems.py, Demucs).
     Chords are read from the instruments only: no singing, no drums.
     (Without Demucs: drums and transients are removed from the full mix instead.)
  2. Track the beats on the full mix.
  3. Recognise the chords with a trained neural network (lv-chordia, ISMIR 2019, an ensemble of
     five models that learned from real songs with hand-checked chords, ~170 chord types).
     Fallback: compare each beat's 12-note "chroma" profile to chord templates and smooth the
     result with an HMM (the original method).
  4. Give every beat the chord that covers most of it, then tidy up like a musician would:
     no one-beat flickers, and changes that fall between beats move to the bar or half bar.
  5. Read the bass note from the bass part to confirm or fix slash chords (G/B, C/E ...).
  6. Detect the key and guess where bar 1 starts (assumes 4/4).
"""
from __future__ import annotations

import functools
import hashlib
import os
import re
import threading
import traceback
from contextlib import contextmanager
from typing import Callable, Optional

import librosa
import numpy as np
import soundfile as sf

import stems

SR = 22050
HOP = 512
BINS_PER_OCTAVE = 36

SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
FLAT_MAJOR_KEYS = {5, 10, 3, 8, 1, 6}  # F Bb Eb Ab Db Gb (and their relative minors)

# quality -> (intervals above the root, template weights, prior)
# These are the chords the fallback template method knows; the prior gently prefers plain triads.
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
# Every quality the app can show (the neural network knows more than the templates)
INTERVALS: dict[str, tuple[int, ...]] = {q: v[0] for q, v in QUALITIES.items()} | {
    "6": (0, 4, 7, 9), "m6": (0, 3, 7, 9), "7sus4": (0, 5, 7, 10), "dim7": (0, 3, 6, 9),
    "m7b5": (0, 3, 6, 10), "aug": (0, 4, 8),
}

# Krumhansl-Schmuckler key profiles
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

BETA = 25.0          # how sharply similarity turns into probability
P_SELF = 0.6         # HMM: chance a chord carries on to the next beat
OFF_KEY_PENALTY = 0.02
UNSURE = 0.75        # a beat is "unsure" when its chord covers less than this share of it
SLASH_RATIO = 1.3    # bass note must be this much stronger than the root to make a slash chord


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


# ---------------------------------------------------------------- neural chord recognition

# Harte chord syntax (what the network outputs), e.g. "D:maj/3", "A:min7", "C:sus4(b7)"
_NOTE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_DEGREE = {"1": 0, "b2": 1, "2": 2, "#2": 3, "b3": 3, "3": 4, "4": 5, "#4": 6, "b5": 6, "5": 7,
           "#5": 8, "b6": 8, "6": 9, "bb7": 9, "b7": 10, "7": 11, "9": 2, "b9": 1}
_HARTE_QUALITY = {
    "maj": "", "min": "m", "7": "7", "maj7": "maj7", "min7": "m7", "sus2": "sus2", "sus4": "sus4",
    "sus4(b7)": "7sus4", "dim": "dim", "dim7": "dim7", "hdim7": "m7b5", "aug": "aug",
    "maj6": "6", "min6": "m6",
    # extended chords are written as their simpler 7th chord, the way most chord charts do
    "9": "7", "maj9": "maj7", "min9": "m7", "11": "7sus4", "13": "7", "min11": "m7",
}

# The network's weights ship in old PyTorch "pickle" files. Newer PyTorch refuses those by default,
# so they are only loaded after checking they are exactly the files we inspected (plain weights).
_MODEL_SHA256 = {
    0: "921b42d5d1cf9ce1c0c0e45a74d409b8066e0acec46058ef74e24ee0fb540761",
    1: "bcb75859e0efa256696cf5da396b320093317b9b1d9560c304f46c25fe1f8b17",
    2: "acddf85c3fff29954c4877021177d72e2cba9f729ce80c1010f054c477bf3f61",
    3: "65d81a3ab73435aaaade586981b4cabdf57b8953d76052703e6968c32ef8421c",
    4: "5ff6b0ec85640e17a09a9b3de68c93fdd45adc24488e8fa9be5715c28d561122",
}
_neural_lock = threading.Lock()
_verified = False


def parse_harte(label: str) -> Optional[tuple[int, str, Optional[int]]]:
    """'D:maj/3' -> (2, '', 6).  'N' / 'X' -> None."""
    label = label.strip()
    if not label or label[0] not in _NOTE:
        return None
    m = re.match(r"^([A-G])([#b]*)(?::([^/]*))?(?:/(.+))?$", label)
    if not m:
        return None
    root = (_NOTE[m.group(1)] + m.group(2).count("#") - m.group(2).count("b")) % 12
    q_raw = m.group(3) or "maj"
    quality = _HARTE_QUALITY.get(q_raw, "m" if q_raw.startswith("min") else "")
    bass = None
    if m.group(4) and m.group(4) in _DEGREE:
        bass = (root + _DEGREE[m.group(4)]) % 12
        if bass == root:
            bass = None
    return root, quality, bass


@contextmanager
def _trusted_model_load():
    """Let torch.load read the (checked) legacy weight files while the network loads."""
    global _verified
    import torch
    from lv_chordia.chord_recognition import MODEL_NAMES
    from lv_chordia.mir.common import CACHE_DATA_PATH

    if not _verified:
        for i, name in enumerate(MODEL_NAMES):
            with open(os.path.join(CACHE_DATA_PATH, name + ".sdict"), "rb") as f:
                if hashlib.sha256(f.read()).hexdigest() != _MODEL_SHA256[i]:
                    raise RuntimeError(f"chord model file {i} isn't the expected one")
        _verified = True
    original = torch.load
    torch.load = functools.partial(original, weights_only=False)
    try:
        yield
    finally:
        torch.load = original


def neural_segments(wav_path: str) -> Optional[list[tuple[float, float, Optional[tuple]]]]:
    """Run the trained chord network. Returns [(start, end, (root, quality, bass) or None)], or
    None if the network isn't available (then the template method is used)."""
    if os.environ.get("CF_NO_NEURAL"):
        return None
    try:
        from lv_chordia import chord_recognition
    except Exception:
        return None
    try:
        with _neural_lock, _trusted_model_load():
            out = chord_recognition(wav_path, "submission")
    except Exception:
        traceback.print_exc()
        return None
    return [(float(s["start_time"]), float(s["end_time"]), parse_harte(s["chord"])) for s in out]


def _beats_from_segments(segs, edges: np.ndarray) -> tuple[list, np.ndarray]:
    """For each beat [edges[i], edges[i+1]) the chord covering most of it, and that share."""
    labels, conf = [], np.zeros(len(edges) - 1)
    k = 0
    for i in range(len(edges) - 1):
        a, b = edges[i], edges[i + 1]
        while k < len(segs) and segs[k][1] <= a:
            k += 1
        cover: dict = {}
        j = k
        while j < len(segs) and segs[j][0] < b:
            ov = min(b, segs[j][1]) - max(a, segs[j][0])
            if ov > 0:
                cover[segs[j][2]] = cover.get(segs[j][2], 0.0) + ov
            j += 1
        if not cover:
            labels.append(None)
            conf[i] = 1.0
            continue
        best = max(cover, key=cover.get)
        labels.append(best)
        conf[i] = cover[best] / max(b - a, 1e-6)
    return labels, conf


# ---------------------------------------------------------------- musical tidy-up

def _runs(labels: list) -> list[tuple[int, int]]:
    """[(start, end)) of runs of equal labels."""
    out, i = [], 0
    while i < len(labels):
        j = i
        while j + 1 < len(labels) and labels[j + 1] == labels[i]:
            j += 1
        out.append((i, j + 1))
        i = j + 1
    return out


def _downbeat_phase(labels: list) -> int:
    """The bar phase (0-3) on which most chord changes land."""
    changes = [s for s, _ in _runs(labels)[1:] if labels[s] is not None]
    if not changes:
        return 0
    return max(range(4), key=lambda p: (sum((c - p) % 4 == 0 for c in changes), -p))


def _same_chord(a, b) -> bool:
    return a is not None and b is not None and a[:2] == b[:2]


def tidy(labels: list, conf: np.ndarray) -> list:
    """Remove one-beat flickers and move unsure chord changes onto the bar or half bar."""
    labels = list(labels)
    n = len(labels)
    # 1. A one-beat chord between two others is almost always a mistake: give it to a neighbour.
    #    (A slash-bass-only change, e.g. G -> G/B for a beat, is a bass walk: keep the main chord.)
    for _ in range(3):
        changed = False
        for s, e in _runs(labels):
            if e - s != 1 or labels[s] is None:
                continue
            prev = labels[s - 1] if s > 0 else None
            nxt = labels[e] if e < n else None
            if prev is None and nxt is None:
                continue
            if prev is None or (nxt is not None and _same_chord(nxt, labels[s])
                                and not _same_chord(prev, labels[s])):
                labels[s] = nxt
            else:
                labels[s] = prev
            changed = True
        if not changed:
            break

    # 2. Chords change on beat 1 or 3 of a 4/4 bar. A change on beat 2 or 4 whose neighbouring
    #    beat is unsure (the change really fell between beats) moves to the nearest strong beat.
    phase = _downbeat_phase(labels)
    runs = _runs(labels)
    for r in range(1, len(runs)):
        s = runs[r][0]
        if (s - phase) % 2 == 0 or labels[s] is None or labels[s - 1] is None:
            continue
        prev_len, this_len = s - runs[r - 1][0], runs[r][1] - s
        early = conf[s - 1] < UNSURE and prev_len > 2      # beat s-1 already sounds like the new chord
        late = conf[s] < UNSURE and this_len > 2           # beat s still sounds like the old chord
        if early and (not late or conf[s - 1] <= conf[s]):
            labels[s - 1] = labels[s]
        elif late:
            labels[s] = labels[s - 1]
    return labels


# ---------------------------------------------------------------- main entry

def analyze(path: str, progress: Optional[Callable[[str], None]] = None,
            work_dir: Optional[str] = None) -> dict:
    say = progress or (lambda _m: None)
    work_dir = work_dir or os.path.dirname(os.path.abspath(path))

    say("Loading audio")
    y, _ = librosa.load(path, sr=SR, mono=True)
    duration = len(y) / SR
    if duration < 5:
        raise ValueError("The audio is shorter than 5 seconds.")

    # 1. Stems: chords from the instruments, bass note from the bass part
    parts = stems.separate(path, work_dir, say)
    y_bass = None
    if parts:
        y_harm, _ = librosa.load(parts["harmony"], sr=SR, mono=True)
        y_bass, _ = librosa.load(parts["bass"], sr=SR, mono=True)
        harm_path = parts["harmony"]
    else:
        say("Separating harmony from drums")
        y_harm = librosa.effects.harmonic(y, margin=3.0)
        harm_path = os.path.join(work_dir, "harmony.wav")
        sf.write(harm_path, y_harm, SR)
    y_harm = y_harm[: len(y)]

    say("Finding the beat")
    rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
    tempo, beats = _beat_grid(y, len(rms))

    say("Listening for notes")
    tuning = librosa.estimate_tuning(y=y_harm, sr=SR)
    fmin = librosa.note_to_hz("C1")

    def cqt(sig, octaves):
        C = np.abs(librosa.cqt(sig, sr=SR, hop_length=HOP, fmin=fmin, n_bins=octaves * BINS_PER_OCTAVE,
                               bins_per_octave=BINS_PER_OCTAVE, tuning=tuning))
        return np.log1p(10.0 * C)

    C = cqt(y_harm, 7)
    chroma = librosa.feature.chroma_cqt(C=C, sr=SR, hop_length=HOP, fmin=fmin,
                                        bins_per_octave=BINS_PER_OCTAVE, norm=None)
    if y_bass is not None:  # the bass part, low register only (C1 to about F#3)
        Cb = cqt(np.pad(y_bass, (0, max(0, len(y) - len(y_bass))))[: len(y)], 3)
        Cb = Cb[: 2 * BINS_PER_OCTAVE + BINS_PER_OCTAVE // 2]
    else:
        Cb = C[: 2 * BINS_PER_OCTAVE + BINS_PER_OCTAVE // 2]
    bass = librosa.feature.chroma_cqt(C=Cb, sr=SR, hop_length=HOP, fmin=fmin,
                                      bins_per_octave=BINS_PER_OCTAVE, norm=None)
    n = min(chroma.shape[1], bass.shape[1], len(rms))
    chroma, bass, rms = chroma[:, :n], bass[:, :n], rms[:n]
    beats = beats[beats < n]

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

    say("Recognising the chords")
    edges = np.r_[beat_times, duration]
    segs = neural_segments(harm_path)
    if segs:
        method = "neural"
        labels, conf = _beats_from_segments(segs, edges)
        labels = [None if silent[i] else lab for i, lab in enumerate(labels)]
    else:
        method = "templates"
        labels, conf = _template_labels(beat_chroma, silent, scale)
    if parts:
        method += "+stems"
    labels = tidy(labels, conf)

    flats = ((tonic + 3) % 12 if mode == "minor" else tonic) in FLAT_MAJOR_KEYS

    # Trim silence ("no chord") at the very start and end
    played = [i for i, lab in enumerate(labels) if lab is not None]
    if played:
        lo, hi = played[0], played[-1] + 1
        end_time = beat_times[hi] if hi < nb else duration
        labels, beat_times, beat_bass = labels[lo:hi], beat_times[lo:hi], beat_bass[:, lo:hi]
        beat_chroma, beat_mfcc, beat_rms = beat_chroma[:, lo:hi], beat_mfcc[:, lo:hi], beat_rms[lo:hi]
        nb = hi - lo
        duration_end = float(end_time)
    else:
        duration_end = duration

    say("Finishing up")
    segments = []
    for i, j1 in _runs(labels):
        lab = labels[i]
        root, quality, bass_pc = (None, "", None) if lab is None else lab
        if root is not None:
            bass_pc = _check_bass(beat_bass[:, i:j1].mean(axis=1), root, quality, bass_pc,
                                  trust_model=(method.startswith("neural")), bass_part=y_bass is not None)
        end = beat_times[j1] if j1 < nb else duration_end
        segments.append({"start": round(float(beat_times[i]), 3), "end": round(float(end), 3),
                         "beat_start": i, "beats": j1 - i, "root": root, "quality": quality,
                         "bass": bass_pc, "label": chord_name(root, quality, bass_pc, flats)})

    # Merge neighbours that became identical after the bass check
    merged = []
    for s in segments:
        if merged and merged[-1]["label"] == s["label"]:
            merged[-1]["end"] = s["end"]
            merged[-1]["beats"] += s["beats"]
        else:
            merged.append(s)
    segments = merged

    beat_list = []
    for s in segments:
        for k in range(s["beats"]):
            idx = s["beat_start"] + k
            beat_list.append({"time": round(float(beat_times[idx]), 3), "root": s["root"],
                              "quality": s["quality"], "bass": s["bass"], "label": s["label"]})

    phase = _downbeat_phase([(s["root"], s["quality"]) if s["root"] is not None else None
                             for s in segments for _ in range(s["beats"])])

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
        "method": method,
        # removed before the result is sent to the browser
        "_features": {"chroma": beat_chroma, "mfcc": beat_mfcc, "rms": beat_rms},
        "_vocals": parts.get("vocals") if parts else None,
    }


def _check_bass(b: np.ndarray, root: int, quality: str, model_bass: Optional[int],
                trust_model: bool, bass_part: bool) -> Optional[int]:
    """Decide the slash bass note from the bass register (the bass part when we have it)."""
    cand = int(np.argmax(b))
    tones = {(root + iv) % 12 for iv in INTERVALS.get(quality, (0, 4, 7))[1:]}
    if model_bass is not None:
        tones.add(model_bass)
    if cand != root and cand in tones and b[cand] > SLASH_RATIO * b[root]:
        if trust_model and not bass_part and model_bass is not None and cand != model_bass:
            return model_bass  # the full mix is a weak witness: keep the network's choice
        return cand
    if model_bass is not None and bass_part and cand == root and b[root] > SLASH_RATIO * b[model_bass]:
        return None  # the bass player is clearly on the root
    return model_bass if trust_model else None


def _template_labels(beat_chroma: np.ndarray, silent: np.ndarray, scale: set[int]):
    """The original method: chord templates + key preference + HMM smoothing."""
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
    path_ = librosa.sequence.viterbi(lik, librosa.sequence.transition_loop(n_states, P_SELF))
    labels = [None if s == n_states - 1 else (*CHORDS[s], None) for s in path_]
    conf = np.array([lik[s, i] for i, s in enumerate(path_)])
    return labels, conf
