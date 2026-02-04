from typing import Iterable, List, Dict, Optional


def simple_chunk(
    texts: Iterable[str],
    chunk_size: int = 512,
    overlap: int = 64,
    source: Optional[str] = None,
    modality: str = "text",
) -> List[Dict]:
    """
    Very simple sliding-window text chunking.

    Returns a list of dicts:
    {
        "id": str,
        "text": str,
        "source": str,
        "modality": str,
    }
    """
    chunks: List[Dict] = []
    chunk_id = 0
    for doc_idx, text in enumerate(texts):
        words = text.split()
        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunk_words = words[start:end]
            if not chunk_words:
                break
            chunk_text = " ".join(chunk_words)
            chunks.append(
                {
                    "id": f"{source or 'doc'}-{doc_idx}-{chunk_id}",
                    "text": chunk_text,
                    "source": source or f"doc-{doc_idx}",
                    "modality": modality,
                }
            )
            chunk_id += 1
            if end == len(words):
                break
            start = end - overlap
    return chunks

