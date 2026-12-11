"""Split a song into sections (Intro, Verse, Pre-Chorus, Chorus, Bridge, Instrumental, Outro).

Works on bars (4/4, using the engine's downbeat guess):
  1. Describe each bar by its notes (chroma), its sound/texture (MFCC) and loudness.
  2. Compare every bar with every other bar and find where the song changes character
     (novelty along the diagonal of that similarity matrix).
  3. The singing (from the lyrics timings) marks the Intro, Outro and instrumental breaks.
  4. Group sections that sound alike, then name the groups: the one that repeats most and is
     loudest is the Chorus, the first one sung is the Verse, a part that only appears late is
     the Bridge, and a part that always leads into the Chorus is the Pre-Chorus.
This is a best guess. The app lets you rename or move sections.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

MIN_BARS = 4


def _bars(n_beats: int, phase: int, per_bar: int = 4) -> list[tuple[int, int]]:
    starts = list(range(phase, n_beats, per_bar))
    if not starts:
        return [(0, n_beats)]
    if phase >= 2:
        starts.insert(0, 0)  # a pickup of 2+ beats counts as its own (short) bar
    elif phase > 0:
        starts[0] = 0  # a 1-beat pickup is folded into bar 1
    return [(s, starts[i + 1] if i + 1 < len(starts) else n_beats) for i, s in enumerate(starts)]


def _zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-9)


def _novelty(S: np.ndarray, half: int = 4) -> np.ndarray:
    n = len(S)
    g = np.exp(-0.5 * (np.linspace(-1.5, 1.5, 2 * half) ** 2))
    k = np.outer(g, g) * np.outer(np.r_[-np.ones(half), np.ones(half)], np.r_[-np.ones(half), np.ones(half)])
    pad = np.pad(S, half, mode="edge")
    nov = np.array([np.sum(pad[i:i + 2 * half, i:i + 2 * half] * k) for i in range(n)])
    nov = np.maximum(nov, 0)
    return nov / (nov.max() + 1e-9)


def _split_threshold(values: list[float], default: float) -> float:
    """Best split between 'same section' and 'different section' similarities (Otsu)."""
    v = np.sort(np.array(values))
    if len(v) < 4 or v[-1] - v[0] < 0.05:
        return default
    best, best_t = -1.0, default
    for i in range(1, len(v)):
        a, b = v[:i], v[i:]
        score = len(a) * len(b) * (a.mean() - b.mean()) ** 2
        if score > best:
            best, best_t = score, (v[i - 1] + v[i]) / 2
    return float(np.clip(best_t, 0.55, 0.9))


def find_sections(result: dict, features: dict, words: Optional[list[dict]] = None) -> list[dict]:
    beats = result["beats"]
    nb = len(beats)
    bars = _bars(nb, result.get("downbeat_offset", 0))
    n = len(bars)
    if n < 8:
        return [{"label": "Song", "bar": 0, "beat_start": 0, "start": beats[0]["time"] if beats else 0}]

    times = [b["time"] for b in beats] + [result["duration"]]
    bar_t = [(times[a], times[b]) for a, b in bars]

    # 1. Bar features
    chroma = np.array([features["chroma"][:, a:b].mean(axis=1) for a, b in bars])
    chroma /= np.linalg.norm(chroma, axis=1, keepdims=True) + 1e-9
    mfcc = _zscore(np.array([features["mfcc"][1:, a:b].mean(axis=1) for a, b in bars]))
    energy = np.log(np.array([features["rms"][a:b].mean() for a, b in bars]) + 1e-6)
    energy_z = (energy - energy.mean()) / (energy.std() + 1e-9)

    # 2. Bar-to-bar similarity and novelty
    Sc = chroma @ chroma.T
    Sc = (Sc - Sc.min()) / (Sc.max() - Sc.min() + 1e-9)
    d = np.linalg.norm(mfcc[:, None, :] - mfcc[None, :, :], axis=2)
    Sm = np.exp(-(d ** 2) / (2 * (np.median(d) + 1e-9) ** 2))
    Se = np.exp(-np.abs(energy_z[:, None] - energy_z[None, :]))
    S = 0.5 * Sc + 0.35 * Sm + 0.15 * Se
    nov = _novelty(S)

    # 3. Where is someone singing?
    have_words = bool(words)
    vocal = np.zeros(n, bool)
    if have_words:
        for w in words:
            mid = (w["start"] + w["end"]) / 2
            for i, (t0, t1) in enumerate(bar_t):
                if t0 <= mid < t1:
                    vocal[i] = True
                    break
        # fill short gaps (breaths, held notes) so a verse isn't cut in two
        i = 1
        while i < n:
            if not vocal[i] and vocal[i - 1]:
                j = i
                while j < n and not vocal[j]:
                    j += 1
                if j < n and j - i < 3:
                    vocal[i:j] = True
                i = j
            else:
                i += 1

    fixed = {0, n}
    if have_words and vocal.any():
        first, last = int(np.argmax(vocal)), int(n - np.argmax(vocal[::-1]))
        if first >= 2:
            fixed.add(first)
        if n - last >= 2:
            fixed.add(last)
        i = first
        while i < last:  # instrumental breaks of 4+ bars in the middle
            if not vocal[i]:
                j = i
                while j < last and not vocal[j]:
                    j += 1
                if j - i >= MIN_BARS:
                    fixed |= {i, j}
                i = j
            else:
                i += 1
        phrase_origin = first
    else:
        phrase_origin = 0

    # 4. Add the strongest changes, preferring 4-bar phrase lines, keeping sections >= 4 bars
    score = nov * np.where((np.arange(n) - phrase_origin) % 4 == 0, 1.35, 1.0)
    thresh = max(0.25, float(score.mean() + 0.5 * score.std()))
    bounds = set(fixed)
    for i in np.argsort(-score):
        i = int(i)
        if score[i] < thresh or len(bounds) - 1 >= n / 6:
            break
        if all(abs(i - b) >= MIN_BARS for b in bounds):
            bounds.add(i)
    edges = sorted(bounds)
    segs = [(edges[k], edges[k + 1]) for k in range(len(edges) - 1)]

    # 5. Group segments that sound alike
    def seg_sim(a, b):
        (a0, a1), (b0, b1) = a, b
        la, lb = a1 - a0, b1 - b0
        if min(la, lb) / max(la, lb) < 0.5:
            return 0.0
        L = min(la, lb)
        return float(np.mean([S[a0 + k, b0 + k] for k in range(L)]))

    is_vocal = [bool(vocal[a:b].mean() >= 0.5) if have_words else True for a, b in segs]
    sung = [k for k in range(len(segs)) if is_vocal[k]]
    pair_sims = [seg_sim(segs[i], segs[j]) for x, i in enumerate(sung) for j in sung[x + 1:]]
    t = _split_threshold(pair_sims, 0.8)
    group = [-1] * len(segs)
    reps: list[int] = []
    for k in sung:
        sims = [seg_sim(segs[k], segs[r]) for r in reps]
        if sims and max(sims) >= t:
            group[k] = group[reps[int(np.argmax(sims))]]
        else:
            group[k] = len(reps)
            reps.append(k)

    # 6. Name the groups
    seg_energy = [float(energy_z[a:b].mean()) for a, b in segs]
    members: dict[int, list[int]] = {}
    for k, g in enumerate(group):
        if g >= 0:
            members.setdefault(g, []).append(k)
    names: dict[int, str] = {}
    if members:
        repeated = [g for g, m in members.items() if len(m) >= 2] or list(members)
        chorus = max(repeated, key=lambda g: len(members[g]) + 1.2 * np.mean([seg_energy[k] for k in members[g]]))
        names[chorus] = "Chorus"
        first_chorus = members[chorus][0]
        others = sorted((g for g in members if g != chorus), key=lambda g: members[g][0])
        second_chorus = members[chorus][min(1, len(members[chorus]) - 1)]
        for g in others:
            m = members[g]
            leads_in = all(k + 1 < len(segs) and group[k + 1] == chorus for k in m)
            after_verse = all(k > 0 and group[k - 1] >= 0 and group[k - 1] not in (chorus, g) for k in m)
            if m[0] > first_chorus and (len(m) == 1 or m[0] > second_chorus):
                names[g] = "Bridge"
            elif leads_in and after_verse:
                names[g] = "Pre-Chorus"
            else:
                names[g] = "Verse"

    labels = []
    first_sung = sung[0] if sung else None
    last_sung = sung[-1] if sung else None
    for k, (a, b) in enumerate(segs):
        if group[k] >= 0:
            labels.append(names[group[k]])
        elif first_sung is not None and k < first_sung:
            labels.append("Intro")
        elif last_sung is not None and k > last_sung:
            labels.append("Outro")
        else:
            labels.append("Instrumental")
    if not have_words:  # no lyrics: a quiet first/last section that never comes back is the intro/outro
        for k, name in ((0, "Intro"), (len(segs) - 1, "Outro")):
            a, b = segs[k]
            short = b - a <= 6
            if len(segs) > 2 and seg_energy[k] < 0 and (short or len(members.get(group[k], [])) == 1):
                labels[k] = name

    # Merge neighbours with the same name, number the verses
    out, verse_n = [], 0
    for k, (a, b) in enumerate(segs):
        if out and out[-1]["_base"] == labels[k]:
            continue
        name = labels[k]
        if name == "Verse":
            verse_n += 1
            name = f"Verse {verse_n}"
        start_beat = bars[a][0]
        out.append({"_base": labels[k], "label": name, "bar": a, "beat_start": start_beat,
                    "start": round(times[start_beat], 2)})
    for s in out:
        del s["_base"]
    if verse_n == 1:
        for s in out:
            if s["label"] == "Verse 1":
                s["label"] = "Verse"
    return out


def assign_words(beats: list[dict], duration: float, words: list[dict]) -> list[str]:
    """Return the lyric text sung during each beat (by each word's start time)."""
    times = [b["time"] for b in beats] + [duration]
    out = [""] * len(beats)
    j = 0
    for w in sorted(words, key=lambda w: w["start"]):
        while j + 1 < len(beats) and times[j + 1] <= w["start"]:
            j += 1
        if times[0] - 0.5 <= w["start"] < duration:
            out[j] = (out[j] + " " + w["text"]).strip()
    return out
