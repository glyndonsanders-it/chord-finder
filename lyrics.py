"""Write out the sung words with timings, using Whisper (faster-whisper), running locally.

The first run downloads the speech model (about 460 MB for "small") into
~/.cache/huggingface. Set CHORD_FINDER_WHISPER_MODEL to "base" for a faster,
smaller, less accurate model, or "medium" for a slower, more accurate one.
"""
from __future__ import annotations

import os
import re
import threading
from typing import Callable, Optional

MODEL_NAME = os.environ.get("CHORD_FINDER_WHISPER_MODEL", "small")
_model = None
_model_lock = threading.Lock()

# Phrases Whisper tends to invent over instrumental music
HALLUCINATIONS = re.compile(
    r"(thanks? (you )?for watching|subscribe|like and subscribe|subtitles by|transcribed by|"
    r"amara\.org|www\.|\.com|♪|♫|\[music\]|\(music\)|music playing)", re.I)


class LyricsUnavailable(Exception):
    pass


def _get_model(say: Callable[[str], None]):
    global _model
    with _model_lock:
        if _model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as e:
                raise LyricsUnavailable("the speech recognition library isn't installed") from e
            say(f"Loading the lyrics model (the first time it downloads about "
                f"{ {'tiny': 75, 'base': 145, 'small': 460, 'medium': 1500}.get(MODEL_NAME, 500)} MB)")
            try:
                _model = WhisperModel(MODEL_NAME, device="auto", compute_type="int8")
            except Exception as e:
                raise LyricsUnavailable(f"couldn't load the lyrics model ({e})") from e
        return _model


def transcribe(path: str, say: Optional[Callable[[str], None]] = None) -> dict:
    """Return {"language": "en", "words": [{"start": s, "end": s, "text": "word"}, ...]}."""
    say = say or (lambda _m: None)
    model = _get_model(say)
    say("Listening for lyrics")
    try:
        segments, info = model.transcribe(
            path, word_timestamps=True, beam_size=5, condition_on_previous_text=False,
            no_speech_threshold=0.6, compression_ratio_threshold=2.2, vad_filter=False)
        words = []
        for seg in segments:
            say(f"Listening for lyrics ({int(seg.end // 60)}:{int(seg.end % 60):02d})")
            text = seg.text.strip()
            if not text or HALLUCINATIONS.search(text):
                continue
            if seg.no_speech_prob > 0.6 and seg.avg_logprob < -0.8:
                continue
            for w in seg.words or []:
                t = w.word.strip()
                if t and w.probability > 0.15:
                    words.append({"start": round(w.start, 2), "end": round(w.end, 2), "text": t})
    except Exception as e:
        raise LyricsUnavailable(f"transcription failed ({e})") from e
    return {"language": info.language, "words": words}
