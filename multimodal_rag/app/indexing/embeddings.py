from functools import lru_cache
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from multimodal_rag.app.config import TEXT_EMBEDDING_MODEL_NAME


@lru_cache(maxsize=1)
def _get_text_model() -> SentenceTransformer:
    return SentenceTransformer(TEXT_EMBEDDING_MODEL_NAME)


def embed_texts(texts: List[str]) -> np.ndarray:
    """Return an array of shape (n_texts, dim)."""
    model = _get_text_model()
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return embeddings

