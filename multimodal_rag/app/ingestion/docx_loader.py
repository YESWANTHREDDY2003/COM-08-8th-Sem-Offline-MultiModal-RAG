from pathlib import Path
from typing import List

import docx  # python-docx


def load_docx(path: Path) -> List[str]:
    """Extract paragraph-level text from a DOCX file."""
    document = docx.Document(str(path))
    paragraphs: List[str] = []
    for para in document.paragraphs:
        text = para.text.strip()
        if text:
            paragraphs.append(text)
    return paragraphs

