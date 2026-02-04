from pathlib import Path
from typing import List, Dict, Any, Optional

import chromadb
from chromadb.config import Settings

from multimodal_rag.app.config import VECTOR_DB_DIR
from multimodal_rag.app.indexing.embeddings import embed_texts


class VectorStore:
    """
    Thin wrapper around ChromaDB for text embeddings.
    Stores:
      - embeddings (vectors)
      - text
      - metadata (source, modality, etc.)
    """

    def __init__(self, collection_name: str = "documents"):
        self._client = chromadb.PersistentClient(
            path=str(Path(VECTOR_DB_DIR)),
            settings=Settings(allow_reset=False),
        )
        self._collection = self._client.get_or_create_collection(collection_name)

    def add_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        # If there is nothing to add (e.g. OCR/doc parsing yielded no text),
        # avoid calling into Chroma with empty embeddings, which raises errors.
        if not chunks:
            return

        texts = [c["text"] for c in chunks]
        ids = [c["id"] for c in chunks]
        metadatas = [
            {
                "source": c.get("source", ""),
                "modality": c.get("modality", "text"),
            }
            for c in chunks
        ]
        embeddings = embed_texts(texts).tolist()

        self._collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

    def semantic_search(
        self,
        query: str,
        top_k: int = 5,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        query_emb = embed_texts([query])[0].tolist()
        query_kwargs: Dict[str, Any] = {
            "query_embeddings": [query_emb],
            "n_results": top_k,
        }
        # Only pass a where filter if it is non-empty; some Chroma versions
        # reject an empty dict.
        if where:
            query_kwargs["where"] = where

        result = self._collection.query(**query_kwargs)
        hits: List[Dict[str, Any]] = []
        for i in range(len(result["ids"][0])):
            hits.append(
                {
                    "id": result["ids"][0][i],
                    "text": result["documents"][0][i],
                    "metadata": result["metadatas"][0][i],
                    "distance": result["distances"][0][i]
                    if "distances" in result
                    else None,
                }
            )
        return hits

