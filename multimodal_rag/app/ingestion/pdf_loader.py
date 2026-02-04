from pathlib import Path
from typing import List

from pypdf import PdfReader


def load_pdf(path: Path) -> List[str]:
    """Extract page-level text from a PDF file."""
    reader = PdfReader(str(path))
    pages: List[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            pages.append(text)
    return pages

