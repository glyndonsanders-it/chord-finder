"""Chord recognition engine.

Pipeline:
  1. Load audio, split off the harmonic part (drums and transients removed).
  2. Track the beats, then split every beat in two ("ticks"), so chords that change on the "and"
     and quick passing chords are heard at their real time.
  3. For every tick build two 12-note "chroma" profiles (how strongly each of C, C# ... B sounds):
     one for the chord register and one for the bass register.
  4. Score each tick against 26 chord types on all 12 roots (triads, 6ths, 7ths, 9ths, 11ths, 13ths,
     altered dominants, diminished, half-diminished, augmented, sus chords). The bass note is used to
     pick the root, which is what tells Am7 from C6 or Em/C from Cmaj7.
  5. Detect the key. Chord changes are weighted by how common they are in gospel, jazz and pop:
     diatonic chords, secondary dominants (A7 in C), b7 and other borrowed chords (Bb, Ab, Fm),
     passing diminished chords and tritone substitutions are all expected; truly random chords are not.
  6. Find the best chord sequence (Viterbi). Chord changes are more likely on a beat than between
     beats, which keeps the timing tight without hiding passing chords.
  7. Name slash chords from the bass (C/E, G/B ...) beat by beat, so walking bass lines show.
  8. Guess where bar 1 starts.
"""
from __future__ import annotations

from typing import Callable, Optional

import librosa
import numpy as np

SR = 22050
HOP = 512
BINS_PER_OCTAVE = 36
TICKS = 2  # analysis steps per beat
FILTER_SCALE = 0.5
N_NOTES = 84          # C1 .. B7
OVERTONES = ((19, 0.25), (28, 0.15), (34, 0.1))  # 3rd, 5th, 7th overtone: (semitones up, strength)

SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
FLAT_MAJOR_KEYS = {5, 10, 3, 8, 1, 6}  # F Bb Eb Ab Db Gb (and their relative minors)

# quality -> (intervals above the root, template weights, prior)
# Weights: root and 3rd/7th (the notes that define a chord) count most; the 5th is often left out by
# keyboard players, so it counts less. The prior gently prefers simpler chords when the notes are unclear.
QUALITIES: dict[str, tuple[tuple[int, ...], tuple[float, ...], float]] = {
    "":      ((0, 4, 7),            (1.0, 0.9, 0.7),                1.00),
    "m":     ((0, 3, 7),            (1.0, 0.9, 0.7),                1.00),
    "7":     ((0, 4, 7, 10),        (1.0, 0.9, 0.6, 0.85),          0.97),
    "maj7":  ((0, 4, 7, 11),        (1.0, 0.9, 0.6, 0.85),          0.97),
    "m7":    ((0, 3, 7, 10),        (1.0, 0.9, 0.6, 0.85),          0.97),
    "6":     ((0, 4, 7, 9),         (1.0, 0.9, 0.6, 0.85),          0.95),
    "m6":    ((0, 3, 7, 9),         (1.0, 0.9, 0.6, 0.85),          0.94),
    "add9":  ((0, 2, 4, 7),         (1.0, 0.8, 0.9, 0.6),           0.95),
    "6/9":   ((0, 2, 4, 7, 9),      (1.0, 0.8, 0.9, 0.5, 0.8),      0.93),
    "9":     ((0, 2, 4, 7, 10),     (1.0, 0.8, 0.9, 0.5, 0.85),     0.94),
    "maj9":  ((0, 2, 4, 7, 11),     (1.0, 0.8, 0.9, 0.5, 0.85),     0.94),
    "m9":    ((0, 2, 3, 7, 10),     (1.0, 0.8, 0.9, 0.5, 0.85),     0.94),
    "m11":   ((0, 2, 3, 5, 7, 10),  (1.0, 0.7, 0.9, 0.8, 0.5, 0.85), 0.92),
    "13":    ((0, 4, 9, 10),        (1.0, 0.9, 0.8, 0.85),          0.93),
    "7b9":   ((0, 1, 4, 7, 10),     (1.0, 0.8, 0.9, 0.5, 0.85),     0.93),
    "7#9":   ((0, 3, 4, 7, 10),     (1.0, 0.8, 0.9, 0.5, 0.85),     0.93),
    "7#5":   ((0, 4, 8, 10),        (1.0, 0.9, 0.8, 0.85),          0.92),
    "aug":   ((0, 4, 8),            (1.0, 0.9, 0.8),                0.92),
    "dim":   ((0, 3, 6),            (1.0, 0.9, 0.8),                0.93),
    "dim7":  ((0, 3, 6, 9),         (1.0, 0.9, 0.8, 0.85),          0.95),
    "m7b5":  ((0, 3, 6, 10),        (1.0, 0.9, 0.8, 0.85),          0.94),
    "mmaj7": ((0, 3, 7, 11),        (1.0, 0.9, 0.6, 0.85),          0.91),
    "sus2":  ((0, 2, 7),            (1.0, 0.85, 0.8),               0.95),
    "sus4":  ((0, 5, 7),            (1.0, 0.85, 0.8),               0.95),
    "7sus4": ((0, 5, 7, 10),        (1.0, 0.85, 0.6, 0.85),         0.94),
    "9sus4": ((0, 2, 5, 7, 10),     (1.0, 0.8, 0.85, 0.5, 0.85),    0.93),
}
# Chords a player would treat as "the same chord, different colour"
FAMILY = {q: f for f, qs in {
    "major": ("", "maj7", "6", "add9", "6/9", "maj9", "sus2"),
    "dominant": ("7", "9", "13", "7b9", "7#9", "7#5"),
    "minor": ("m", "m7", "m6", "m9", "m11", "mmaj7"),
    "sus": ("sus4", "7sus4", "9sus4"),
    "dim": ("dim", "dim7"),
    "half-dim": ("m7b5",),
    "aug": ("aug",),
}.items() for q in qs}
DOMINANT = {"", "7", "9", "13", "7b9", "7#9", "7#5", "aug", "7sus4", "9sus4"}
# chord tones that may be written as a slash bass (C/E, C7/Bb, G/B ...); 9ths, 11ths and 13ths are not
SLASH_INTERVALS = {3, 4, 6, 7, 8, 10, 11}

# Krumhansl-Schmuckler key profiles
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

BETA = 22.0          # how sharply a matching score turns into probability
W_BASS_ROOT = 0.30   # bonus when the bass plays the chord's root
W_BASS_TONE = 0.20   # smaller bonus when the bass plays the 3rd, 5th or 7th (an inversion: C/E, Ab/C)
P_CHANGE_BEAT = 0.30     # chance the chord changes on a beat
P_CHANGE_OFFBEAT = 0.06  # chance it changes between beats (pushes and quick passing chords)
HARMONY_EMIT = 0.35      # how much the harmonic expectation also counts while a chord is held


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
PRIORS = np.log(np.array([QUALITIES[q][2] for _, q in CHORDS]))
# the chord tones (other than the root) that a bass player may play under each chord
ROOTS = np.array([r for r, _ in CHORDS])
TONE_MASK = np.zeros((len(CHORDS), 12))
for _k, (_r, _q) in enumerate(CHORDS):
    for _iv in QUALITIES[_q][0][1:]:
        if _iv in SLASH_INTERVALS:
            TONE_MASK[_k, (_r + _iv) % 12] = 1


def key_names(tonic: int, mode: str) -> list[str]:
    """Note names for a key: flat keys use flats; sharp keys still write b3, b6, b7 and b2 as flats
    (Bb and Eb in C, Bb in G ...), the way gospel and jazz charts spell borrowed chords."""
    do = (tonic + 3) % 12 if mode == "minor" else tonic
    if do in FLAT_MAJOR_KEYS:
        return FLAT
    names = list(SHARP)
    for deg in (1, 3, 8, 10):
        pc = (do + deg) % 12
        names[pc] = FLAT[pc]
    return names


def chord_name(root: Optional[int], quality: str = "", bass: Optional[int] = None,
               flats=False) -> str:
    """flats: True/False for all flats/sharps, or a list of 12 note names (see key_names)."""
    if root is None:
        return "N"
    names = flats if isinstance(flats, list) else (FLAT if flats else SHARP)
    if quality in ("dim", "dim7"):
        # passing diminished chords are a raised note: C#dim7 and G#dim7 in C, Edim7 in Eb
        s = SHARP[root] + quality
        if bass is not None and bass != root:
            s += "/" + names[bass]
        return s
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


def harmony_weights(tonic: int, mode: str) -> np.ndarray:
    """How expected each chord is in this key, from 1 (diatonic) down to 0.3 (unrelated).

    Works from the major key (a minor key uses its relative major, plus its own V7 and borrowed chords).
    Common outside chords in gospel, jazz, worship and pop count as expected too.
    """
    do = (tonic + 3) % 12 if mode == "minor" else tonic
    major = {(do + s) % 12 for s in (0, 2, 4, 5, 7, 9, 11)}
    w = np.empty(len(CHORDS))
    for k, (r, q) in enumerate(CHORDS):
        tones = {(r + iv) % 12 for iv in QUALITIES[q][0]}
        deg = (r - do) % 12
        if tones <= major:
            w[k] = 1.0
        elif q in DOMINANT and deg in (9, 11, 0, 2, 4, 7):   # secondary dominants: A7 B7 C7 D7 E7 (in C), G7 alterations
            w[k] = 0.8
        elif q in ("dim7", "dim"):                           # passing diminished chords (C#dim7, F#dim7 ...)
            w[k] = 0.75
        elif q in ("m7b5",) and deg in (2, 6, 11, 4, 9):     # minor ii-V's: Dm7b5 G7, F#m7b5 B7 ...
            w[k] = 0.75
        elif deg in (10, 8, 3) and q in ("", "7", "9", "13", "maj7", "add9", "6", "maj9", "6/9", "sus2", "sus4", "9sus4"):
            w[k] = 0.75                                      # b7, b6, b3 (Bb, Ab, Eb in C)
        elif deg == 5 and q in ("m", "m6", "m7", "m9", "mmaj7"):
            w[k] = 0.75                                      # iv (Fm, Fm6 in C)
        elif deg in (1, 6) and q in DOMINANT:
            w[k] = 0.6                                       # tritone subs (Db7 -> C, Gb7 -> F)
        elif deg in (0, 2, 4, 7, 9) and q in ("m", "m7", "m9", "m11", "7", "9", "m6"):
            w[k] = 0.6                                       # parallel / modal (Cm, Gm7 -> C7 -> F ...)
        else:
            w[k] = 0.3
    return w


_HARMONY = {(t, m): harmony_weights(t, m) for t in range(12) for m in ("major", "minor")}


def key_from_chords(states: np.ndarray, chroma_mean: np.ndarray) -> tuple[int, str, float]:
    """Pick the key in which the detected chords fit best, with resolutions to the tonic (V-I) as a bonus."""
    if len(states) == 0:
        return detect_key(chroma_mean)
    changes = np.flatnonzero(np.diff(states)) + 1
    best, best_score = None, -1e9
    for (tonic, mode), w in _HARMONY.items():
        fit = float(np.mean(w[states]))
        cadences = 0
        for k in changes:
            (r0, q0), (r1, q1) = CHORDS[states[k - 1]], CHORDS[states[k]]
            if r1 == tonic and (r0 - tonic) % 12 == 7 and q0 in DOMINANT and (q1.startswith("m") == (mode == "minor")):
                cadences += 1
        r = np.corrcoef(chroma_mean, np.roll(MAJOR_PROFILE if mode == "major" else MINOR_PROFILE, tonic))[0, 1]
        score = fit + 0.5 * cadences / max(1, len(changes)) + 0.15 * r
        if score > best_score:
            best, best_score = (tonic, mode, float(r)), score
    return best


def _beat_grid(y: np.ndarray, n_frames: int) -> tuple[float, np.ndarray]:
    onset = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    # keep only the attacks that stand out from their surroundings (steady noise, reverb and pads
    # otherwise pull the tracker to the wrong speed)
    onset = np.maximum(0.0, onset - np.convolve(onset, np.ones(15) / 15, mode="same"))
    _, beats = librosa.beat.beat_track(onset_envelope=onset, sr=SR, hop_length=HOP, trim=False)
    beats = np.unique(beats[(beats > 0) & (beats < n_frames)])
    if len(beats) < 8:  # no clear pulse (e.g. ambient): fall back to a fixed 0.5 s grid
        step = int(round(0.5 * SR / HOP))
        return 120.0, np.arange(step, n_frames, step)
    tempo = 60.0 / float(np.median(np.diff(beats)) * HOP / SR)
    if tempo < 60:  # locked on to every other beat (slow songs without drums): fill in the missing beats
        beats = np.unique(np.concatenate([beats, (beats[:-1] + beats[1:]) // 2]))
        tempo *= 2
    return tempo, beats


def _pool(feat: np.ndarray, bounds: np.ndarray, how=np.mean) -> np.ndarray:
    """Aggregate frames between consecutive boundaries (one column per interval)."""
    out = np.zeros((feat.shape[0], len(bounds) - 1))
    for i in range(len(bounds) - 1):
        a, b = bounds[i], max(bounds[i + 1], bounds[i] + 1)
        out[:, i] = how(feat[:, a:b], axis=1)
    return out


def _transcribe(spec: np.ndarray) -> np.ndarray:
    """Turn a semitone spectrum into note strengths, removing the overtones that sound like other notes.

    A note's 3rd, 5th and 7th overtones sound like its 5th, major 3rd and b7 (a low G "contains" D, B
    and F), which makes plain triads look like 7th or maj7 chords. Working up from the lowest note, each
    note's expected overtones are taken away from the notes above it.
    """
    out = spec.copy()
    for n in range(out.shape[0]):
        for step, part in OVERTONES:
            if n + step < out.shape[0]:
                out[n + step] = np.maximum(0.0, out[n + step] - part * out[n])
    return np.sqrt(out)


def _fold(notes: np.ndarray, first_pc: int) -> np.ndarray:
    """Add note activations up into 12 pitch classes."""
    out = np.zeros((12, notes.shape[1]))
    for i in range(notes.shape[0]):
        out[(first_pc + i) % 12] += notes[i]
    return out


def _viterbi(log_emit: np.ndarray, log_p_stay: np.ndarray, log_p_change: np.ndarray,
             log_target: np.ndarray) -> np.ndarray:
    """Viterbi with a change probability that varies per step and a weight for each target state.

    log_emit: (S, T). log_p_stay / log_p_change: (T,) for the step into t. log_target: (S,) normalised.
    """
    S, T = log_emit.shape
    delta = log_target + log_emit[:, 0]
    back = np.zeros((S, T), dtype=np.int32)
    idx = np.arange(S)
    for t in range(1, T):
        order = np.argsort(delta)
        best, second = order[-1], order[-2]
        best_other = np.where(idx == best, delta[second], delta[best])
        from_other = np.where(idx == best, second, best)
        stay = delta + log_p_stay[t]
        go = best_other + log_p_change[t] + log_target
        take_stay = stay >= go
        back[:, t] = np.where(take_stay, idx, from_other)
        delta = np.where(take_stay, stay, go) + log_emit[:, t]
    path = np.empty(T, dtype=np.int32)
    path[-1] = int(np.argmax(delta))
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[path[t], t]
    return path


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
    # Semitone spectrum C1..B7. filter_scale < 1 gives shorter analysis windows, so low notes are placed
    # in time accurately.
    C = np.abs(librosa.cqt(y_harm, sr=SR, hop_length=HOP, fmin=librosa.note_to_hz("C1") * 2 ** (-1 / 36),
                           n_bins=N_NOTES * 3, bins_per_octave=36, tuning=tuning, filter_scale=FILTER_SCALE))
    C = C.reshape(N_NOTES, 3, -1)[:, 1]  # three bins per semitone: keep the one centred on the note
    # Short windows let a loud note leak into its neighbours: keep only what stands above them
    C = np.maximum(0.0, C - 0.5 * (np.roll(C, 1, axis=0) + np.roll(C, -1, axis=0)))
    chroma = _fold(np.log1p(10.0 * C), 0)
    rms = rms[: C.shape[1]]
    n = min(chroma.shape[1], len(rms))
    chroma, rms, C = chroma[:, :n], rms[:n], C[:, :n]
    beats = beats[beats < n - 1]

    # Beat and tick boundaries (the last beat ends one beat-length later)
    ibi = int(np.median(np.diff(beats))) if len(beats) > 1 else int(0.5 * SR / HOP)
    beat_bounds = np.append(beats, min(n, beats[-1] + ibi))
    mids = ((beat_bounds[:-1] + beat_bounds[1:]) // 2)
    tick_bounds = np.empty(2 * len(beats) + 1, dtype=int)
    tick_bounds[0::2], tick_bounds[1::2] = beat_bounds, mids
    nb, nt = len(beats), 2 * len(beats)

    # Per-beat features (also used for section detection) and per-tick features (for chords)
    beat_chroma = _pool(chroma, beat_bounds, np.median)
    beat_rms = _pool(rms[np.newaxis, :], beat_bounds)[0]
    mfcc = librosa.feature.mfcc(y=y, sr=SR, hop_length=HOP, n_mfcc=13)[:, :n]
    beat_mfcc = _pool(mfcc, beat_bounds)
    beat_times = librosa.frames_to_time(beats, sr=SR, hop_length=HOP)
    tick_times = librosa.frames_to_time(tick_bounds[:-1], sr=SR, hop_length=HOP)
    notes = _transcribe(_pool(C, tick_bounds))      # (84 notes, ticks): which notes are sounding
    tick_treble = _fold(notes[24:], 24)             # C3 and up: the chord
    tick_bass = 0.5 * _fold(notes[:12], 0) + _fold(notes[12:31], 12)  # C1..F#3: the bass line
    tick_rms = _pool(rms[np.newaxis, :], tick_bounds)[0]

    loud = np.percentile(beat_rms, 95) if nb else 0.0
    silent_beat = beat_rms < 0.08 * loud
    # A tick is "no chord" when it is quiet, or when hardly any notes sound (drums or room noise only)
    note_energy = tick_treble.sum(axis=0) + tick_bass.sum(axis=0)
    silent = (tick_rms < 0.08 * loud) | (note_energy < 0.25 * np.percentile(note_energy, 75))

    say("Working out the key")
    weights = beat_rms * ~silent_beat
    chroma_mean = (beat_chroma * weights).sum(axis=1)
    tonic, mode, key_conf = detect_key(chroma_mean)
    flats = key_names(tonic, mode)

    say("Matching chords")
    # chord register: remove the "floor" each tick so only the notes that stand out count
    tr = tick_treble - tick_treble.min(axis=0, keepdims=True)
    tr /= np.linalg.norm(tr, axis=0, keepdims=True) + 1e-9
    bs = tick_bass - tick_bass.min(axis=0, keepdims=True)
    bs /= bs.sum(axis=0, keepdims=True) + 1e-9
    score = TEMPLATES @ tr                                   # (chords, ticks)
    score += W_BASS_ROOT * bs[ROOTS] + W_BASS_TONE * (TONE_MASK @ bs)
    log_emit = BETA * score + PRIORS[:, None]
    # "No chord" state for silence
    n_row = np.where(silent, log_emit.max(axis=0) + 5.0, log_emit.max(axis=0) - 30.0)
    log_emit[:, silent] -= 10.0
    log_emit = np.vstack([log_emit, n_row[None, :]])
    N_STATE = len(CHORDS)

    on_beat = np.arange(nt) % TICKS == 0
    p_change = np.where(on_beat, P_CHANGE_BEAT, P_CHANGE_OFFBEAT)

    def decode(harm):
        emit = log_emit.copy()
        emit[:-1] += HARMONY_EMIT * np.log(harm)[:, None]
        target = np.append(harm, 1.0)
        return _viterbi(emit, np.log(1 - p_change), np.log(p_change), np.log(target / target.sum()))

    state = decode(harmony_weights(tonic, mode))

    # Second look at the key, from the chords found: the key in which the chords make the most sense
    # (jazz and gospel tunes often fool a plain note count).
    new_key = key_from_chords(state[state != N_STATE], chroma_mean)
    if new_key[:2] != (tonic, mode):
        tonic, mode, key_conf = new_key
        flats = key_names(tonic, mode)
        state = decode(harmony_weights(tonic, mode))

    # Trim silence ("no chord") at the very start and end, in whole beats
    played = np.flatnonzero(state != N_STATE)
    if len(played):
        lo, hi = -(-played[0] // TICKS), played[-1] // TICKS + 1   # start on the first beat that has a chord
        if lo >= hi:
            lo = played[0] // TICKS
    else:
        lo, hi = 0, nb
    end_time = float(librosa.frames_to_time(beat_bounds[hi], sr=SR, hop_length=HOP)) if hi < nb else duration
    state = state[lo * TICKS: hi * TICKS]
    tick_bass, tick_times = tick_bass[:, lo * TICKS: hi * TICKS], tick_times[lo * TICKS: hi * TICKS]
    beat_times, beat_chroma = beat_times[lo:hi], beat_chroma[:, lo:hi]
    beat_mfcc, beat_rms = beat_mfcc[:, lo:hi], beat_rms[lo:hi]
    nb = hi - lo

    say("Finishing up")

    def chord_at(s, bass_vec):
        if s == N_STATE:
            return None, "", None
        root, quality = CHORDS[s]
        bass_pc = None
        cand = int(np.argmax(bass_vec))
        if cand != root and (cand - root) % 12 in SLASH_INTERVALS & set(QUALITIES[quality][0]) \
                and bass_vec[cand] > 1.3 * bass_vec[root]:
            bass_pc = cand
        if quality == "6" and cand == (root + 9) % 12 and bass_vec[cand] > 1.3 * bass_vec[root]:
            return (root + 9) % 12, "m7", None                    # C6 over A is Am7
        return root, quality, bass_pc

    def entry(t, s, bass_vec):
        root, quality, bass_pc = chord_at(s, bass_vec)
        return {"time": round(float(t), 3), "root": root, "quality": quality, "bass": bass_pc,
                "label": chord_name(root, quality, bass_pc, flats)}

    # One chord per beat (the one on the beat), plus a "split" chord when a different chord
    # sounds only on the second half of the beat (a quick passing chord).
    beat_list = []
    for b in range(nb):
        t0, t1 = b * TICKS, b * TICKS + 1
        nxt = state[t1 + 1] if t1 + 1 < len(state) else -1
        quick = state[t1] != state[t0] and state[t1] != nxt
        main_bass = tick_bass[:, t0] if quick else tick_bass[:, t0:t1 + 1].mean(axis=1)
        e = entry(beat_times[b], state[t0], main_bass)
        if quick:
            e["split"] = entry(tick_times[t1], state[t1], tick_bass[:, t1])
            if e["split"]["root"] is None:
                del e["split"]
        beat_list.append(e)

    # A held chord is one chord. Melody notes, vocals and bass runs make the colour of a chord flicker
    # (E, Eadd9, Emaj9, E ...) while the player keeps the same chord: give each such run the quality
    # heard for most of it.
    i = 0
    while i < nb:
        root, fam = beat_list[i]["root"], FAMILY.get(beat_list[i]["quality"])
        j = i
        while j + 1 < nb and not beat_list[j].get("split") and beat_list[j + 1]["root"] == root \
                and FAMILY.get(beat_list[j + 1]["quality"]) == fam:
            j += 1
        if root is not None and j > i:
            counts: dict[str, int] = {}
            for e in beat_list[i:j + 1]:
                counts[e["quality"]] = counts.get(e["quality"], 0) + 1
            q = max(counts, key=lambda k: (counts[k], k == "" or k == "m"))
            for e in beat_list[i:j + 1]:
                if e["bass"] is not None and (e["bass"] - root) % 12 not in QUALITIES[q][0]:
                    e["bass"] = None
                e["quality"], e["label"] = q, chord_name(root, q, e["bass"], flats)
        i = j + 1

    # Merge beats into segments (same chord and bass)
    segments = []
    i = 0
    while i < nb:
        j = i
        while j + 1 < nb and beat_list[j + 1]["label"] == beat_list[i]["label"] \
                and not beat_list[j].get("split"):
            j += 1
        b = beat_list[i]
        end = beat_times[j + 1] if j + 1 < nb else end_time
        segments.append({"start": b["time"], "end": round(float(end), 3), "beat_start": i, "beats": j - i + 1,
                         "root": b["root"], "quality": b["quality"], "bass": b["bass"], "label": b["label"]})
        i = j + 1

    # Guess the downbeat: the bar phase on which most chord changes land
    changes = [s["beat_start"] for s in segments[1:] if s["root"] is not None]
    phase = max(range(4), key=lambda p: (sum((c - p) % 4 == 0 for c in changes), -p)) if changes else 0

    used: dict[str, float] = {}
    for b in beat_list:
        for e, w in ((b, 1.0), (b.get("split"), 0.5)):
            if e and e["root"] is not None:
                used[e["label"]] = used.get(e["label"], 0) + w

    return {
        "duration": round(duration, 2),
        "tempo": round(tempo, 1),
        "key": {"tonic": tonic, "mode": mode, "confidence": round(key_conf, 3),
                "name": f"{flats[tonic]} {mode}"},
        "time_signature": 4,
        "downbeat_offset": phase,
        "beats": beat_list,
        "segments": segments,
        "chords_used": sorted(used, key=used.get, reverse=True),
        # per-beat features for section detection (removed before the result is sent to the browser)
        "_features": {"chroma": beat_chroma, "mfcc": beat_mfcc, "rms": beat_rms},
    }
