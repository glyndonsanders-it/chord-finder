"""Split a song into parts (vocals, drums, bass, other instruments), like Logic's Stem Splitter.

Uses Demucs (htdemucs, by Meta, MIT licence). The first time, it downloads the model (about 80 MB)
from the Hugging Face hub. Chords are then read from the instruments only (no singing, no drums),
the bass note from the bass part, and the lyrics from the vocals.

If Demucs isn't installed or fails, separate() returns None and the caller falls back to the
old method (removing drums from the full mix).
"""
from __future__ import annotations

import os
import traceback
from typing import Callable, Optional

import numpy as np

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # Apple silicon: run unsupported ops on CPU

MODEL_NAME = os.environ.get("CF_STEM_MODEL", "htdemucs")
_separator = None


def _device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _get_separator(device: str):
    global _separator
    if _separator is None or _separator[0] != device:
        from demucs.api import Separator
        _separator = (device, Separator(model=MODEL_NAME, device=device, shifts=0, overlap=0.25))
    return _separator[1]


def separate(path: str, out_dir: str, say: Optional[Callable[[str], None]] = None) -> Optional[dict]:
    """Return {"vocals": wav, "bass": wav, "other": wav, "drums": wav, "harmony": wav} (file paths,
    mono, 44.1 kHz), or None when separation isn't available."""
    if os.environ.get("CF_NO_STEMS"):
        return None
    say = say or (lambda _m: None)
    try:
        import librosa
        import soundfile as sf
        import torch
    except ImportError:
        return None

    say("Splitting the song into vocals, drums, bass and instruments (first time: downloading the model)")
    try:
        device = _device()
        try:
            sep = _get_separator(device)
        except Exception:
            traceback.print_exc()
            return None
        y, sr = librosa.load(path, sr=sep.samplerate, mono=False)
        if y.ndim == 1:
            y = np.stack([y, y])
        wav = torch.from_numpy(np.ascontiguousarray(y[:2], dtype=np.float32))
        say("Splitting the song into vocals, drums, bass and instruments (about a minute)")
        try:
            _, parts = sep.separate_tensor(wav, sr)
        except Exception:
            if device == "cpu":
                raise
            traceback.print_exc()  # e.g. an operation the Mac GPU doesn't support: try the CPU
            _, parts = _get_separator("cpu").separate_tensor(wav, sr)
    except Exception:
        traceback.print_exc()
        return None

    os.makedirs(out_dir, exist_ok=True)
    mono = {name: t.mean(0).cpu().numpy().astype(np.float32) for name, t in parts.items()}
    # Instruments that carry the chords: everything except the singing and the drums
    mono["harmony"] = sum(v for k, v in mono.items() if k not in ("vocals", "drums"))
    out = {}
    for name in ("vocals", "bass", "other", "drums", "harmony"):
        if name in mono:
            p = os.path.join(out_dir, f"stem_{name}.wav")
            sf.write(p, mono[name], sr)
            out[name] = p
    return out
