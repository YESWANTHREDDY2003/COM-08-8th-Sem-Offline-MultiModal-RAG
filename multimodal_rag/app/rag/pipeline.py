from typing import Dict, Any, List, Optional

from multimodal_rag.app.rag.retriever import Retriever
from multimodal_rag.app.rag.llm import generate_answer


class RAGPipeline:
    """
    End-to-end RAG pipeline:
    - runs semantic search
    - calls the local LLM with retrieved context
    """

    def __init__(self, retriever: Optional[Retriever] = None):
        self.retriever = retriever or Retriever()

    def answer_question(
        self,
        question: str,
        top_k: int = 5,
        modality: Optional[str] = None,
    ) -> Dict[str, Any]:
        hits = self.retriever.retrieve(query=question, top_k=top_k, modality=modality)
        contexts: List[str] = [h["text"] for h in hits]
        answer = generate_answer(question, contexts)
        return {
            "answer": answer,
            "contexts": hits,
        }

