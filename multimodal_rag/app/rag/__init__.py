"""
RAG pipeline components:
- retriever: wraps vector store semantic search
- llm: local LLM interface (Ollama / llama.cpp)
- pipeline: end-to-end question answering using retrieval + generation
"""

