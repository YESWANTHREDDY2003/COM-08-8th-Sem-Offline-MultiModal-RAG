from pathlib import Path
from typing import List

from PIL import Image
import pytesseract
from pytesseract import TesseractNotFoundError
import streamlit as st


def load_image_as_text(path: Path) -> List[str]:
    """
    Run OCR on an image and return extracted text as a single chunk.
    If Tesseract OCR is not installed, a user-friendly error is shown and
    an empty list is returned instead of raising an exception.
    """
    img = Image.open(str(path))
    try:
        text = pytesseract.image_to_string(img)
    except TesseractNotFoundError:
        st.error(
            "Image OCR requires Tesseract, but it is not installed or not in your PATH.\n"
            "Please install Tesseract (e.g. on macOS: `brew install tesseract`) "
            "and restart the app."
        )
        return []

    text = text.strip()
    return [text] if text else []

