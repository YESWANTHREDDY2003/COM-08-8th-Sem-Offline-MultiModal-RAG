from pathlib import Path
from typing import List

import whisper


_whisper_model = None


def _get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        # "base" is a reasonable tradeoff for CPU; adjust as needed.
        _whisper_model = whisper.load_model("base")
    return _whisper_model


def load_audio_as_text(path: Path) -> List[str]:
    """
    Transcribe an audio file into text using Whisper running locally.
    Returns a single text chunk.
    """
    model = _get_whisper_model()
    result = model.transcribe(str(path))
    text = (result.get("text") or "").strip()
    return [text] if text else []

