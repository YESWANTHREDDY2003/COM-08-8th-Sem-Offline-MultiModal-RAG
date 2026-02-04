from typing import List, Dict, Any, Optional

from multimodal_rag.app.indexing.vector_store import VectorStore


class Retriever:
    """
    Simple wrapper over the VectorStore to perform semantic search.
    In the future you can add:
      - modality-specific filtering
      - hybrid BM25 + vector search
      - cross-encoder re-ranking
    """

    def __init__(self, vector_store: Optional[VectorStore] = None):
        self.vs = vector_store or VectorStore()

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        modality: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        where = {}
        if modality:
            where["modality"] = modality
        return self.vs.semantic_search(query=query, top_k=top_k, where=where)

