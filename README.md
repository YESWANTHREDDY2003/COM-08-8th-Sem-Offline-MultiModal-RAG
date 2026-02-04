<<<<<<< HEAD
# COM-08-8th-Sem-Offline-MultiModal-RAG
“An offline multimodal Retrieval-Augmented Generation (RAG) system using LLMs to ingest, index, and semantically query documents, images, and audio within a unified retrieval framework. Designed for privacy-preserving, local execution without reliance on cloud services.”

# Offline Multimodal Retrieval-Augmented Generation (RAG) System

## Problem Statement

Traditional information retrieval systems face challenges in handling heterogeneous data formats such as text documents, images, and audio, particularly in environments with limited or no internet connectivity. There is a need for a unified, offline-capable system that can semantically retrieve information from diverse data sources and generate meaningful responses using Large Language Models (LLMs).

---

## Objectives

- To design and prototype an **offline-first RAG system** using LLMs  
- To explore ingestion and semantic retrieval of **multimodal data** (text, PDF, images, audio)  
- To investigate **vector-based semantic search** using local embedding models and vector databases  
- To ensure **privacy-preserving execution** without reliance on cloud services  

---

## System Overview

The proposed system is based on a Retrieval-Augmented Generation (RAG) architecture. Multimodal input data is intended to be processed and transformed into embeddings, which are stored in a local vector database. During querying, relevant contextual information is retrieved based on semantic similarity and supplied to a local LLM to generate context-aware responses.

---

## Architecture

**Proposed high-level workflow:**

1. Data Ingestion (Text / PDF / Image / Audio)  
2. Preprocessing and Feature Extraction  
3. Embedding Generation  
4. Local Vector Storage using FAISS  
5. Semantic Retrieval  
6. LLM-based Response Generation  

*(A conceptual architecture diagram is included in the repository.)*

---

## Technologies Considered

- **Programming Language:** Python  
- **LLM Framework:** Hugging Face Transformers / Local LLMs  
- **Embeddings:** Sentence-Transformers  
- **Vector Database:** FAISS  

**Planned Multimodal Processing:**
- OCR techniques for PDFs  
- CLIP-based embeddings for images  
- Whisper-based transcription for audio  

---

## Current Progress

- ✔ Initial text-based data ingestion pipeline (prototype stage)  
- ✔ Local FAISS vector indexing setup  
- ✔ Basic offline semantic retrieval testing  
- ⏳ Multimodal data handling (PDF, image, audio) under development  

> **Note:** The current work primarily focuses on establishing the core RAG pipeline using textual data. Extensions to support additional modalities are planned in subsequent phases.

---

## Offline Capability

The system is designed for **offline operation**. All embeddings, vector indices, and language models are intended to be stored and executed locally. Internet connectivity is required only during the initial setup phase for downloading model dependencies.

---

## Future Scope

- Extension of ingestion pipelines to support PDFs, images, and audio  
- Unified multimodal embedding and retrieval framework  
- Evaluation of retrieval quality and response relevance  
- Development of a user-friendly query interface (CLI / Web-based)  
- Domain-specific optimization and fine-tuning  

---

## Project Status

 **Ongoing – First Review Phase**

---

This repository represents an **academic prototype under active development**.
=======
## Multimodal Offline RAG System

This project is a **multimodal Retrieval-Augmented Generation (RAG) system** designed to work **completely offline**. It can ingest, index, and query:

- **Documents**: PDF, DOCX
- **Images**: (screenshots, scanned pages, etc.)
- **Audio / Voice recordings**: converted to text via local speech-to-text

The system uses a local Large Language Model (LLM) plus local embedding models to perform **semantic retrieval** and generate answers grounded in your own data.

### High-Level Architecture

- **Ingestion layer**
  - Extracts raw content from PDFs, DOCX, images, and audio.
  - Normalizes everything into text segments (chunks) with metadata (source file, page, timestamp, modality).

- **Embedding & Indexing layer**
  - Computes **text embeddings** for all chunks using a local embedding model.
  - Stores vectors and metadata in a local **vector database** (e.g. Chroma / FAISS).
  - Optionally stores **image embeddings** (CLIP) and audio embeddings for richer multimodal search.

- **Query & RAG layer**
  - Accepts a natural language query.
  - Encodes the query into an embedding and performs **semantic search** over the vector index.
  - Feeds retrieved chunks plus the user question into a **local LLM** to generate an answer with citations (which chunks/files were used).

### Suggested Tech Stack (Offline-Friendly)

- **Language**: Python 3.10+
- **Backend API**: FastAPI + Uvicorn
- **Vector DB**: ChromaDB (embedded) or FAISS
- **Text embeddings**: `sentence-transformers` (e.g. `all-MiniLM-L6-v2`) running locally
- **LLM (offline)**:
  - Via `ollama` (e.g. `llama3`, `mistral`) or
  - Via `llama-cpp-python` with a GGUF model file
- **PDF parsing**: `pypdf`
- **DOCX parsing**: `python-docx`
- **OCR for images**: `pytesseract` + Tesseract (system dependency)
- **Speech-to-text**: `openai-whisper` (runs locally, needs ffmpeg)

You can simplify for your final year project by:

- Starting with **PDF + DOCX + audio → text** (via Whisper) only.
- Treating images as either:
  - PDFs with embedded text, or
  - OCR → text, then index as normal text.

### Project Structure

```text
multimodal_rag/
  app/
    main.py              # FastAPI entrypoint (ingestion + query endpoints)
    config.py            # Paths, model names, settings
    ingestion/
      __init__.py
      pdf_loader.py
      docx_loader.py
      image_loader.py
      audio_loader.py
      chunking.py
    indexing/
      __init__.py
      vector_store.py    # Chroma/FAISS wrapper
      embeddings.py      # Text/image/audio embeddings
    rag/
      __init__.py
      retriever.py       # Semantic search across indices
      llm.py             # Local LLM wrapper (Ollama / llama.cpp)
      pipeline.py        # End-to-end RAG orchestration
  requirements.txt
  README.md
```

### How to Run (Offline)

1. **Create a virtual environment**

   ```bash
   cd multimodal_rag  # or the project root
   python -m venv .venv
   source .venv/bin/activate  # on Windows: .venv\\Scripts\\activate
   ```

2. **Install Python dependencies**

   ```bash
   pip install -r requirements.txt
   ```

   - For **Whisper**, you also need `ffmpeg` installed on your system.
   - For **image OCR**, you need **Tesseract** installed and available on the PATH.

3. **Set up a local LLM**

   Easiest option is **Ollama**:

   - Install Ollama (`https://ollama.com`).
   - Pull a model, for example:

     ```bash
     ollama pull llama3
     ```

   - Make sure `LLM_BACKEND="ollama"` and `LLM_MODEL_NAME="llama3"` in `config.py`.

4. **Run the FastAPI server**

   ```bash
   uvicorn multimodal_rag.app.main:app --reload
   ```

   The API will be available at `http://localhost:8000`.

5. **Test ingestion**

   - Send a `POST` request to `http://localhost:8000/ingest` with a file:
     - Form field name: `file`
     - Optional field: `modality` in `{"pdf","docx","image","audio"}`. If omitted, it is inferred from the extension.

   Example using `curl`:

   ```bash
   curl -X POST "http://localhost:8000/ingest" \
     -F "file=@/path/to/document.pdf"
   ```

6. **Ask a question (RAG query)**

   - Send a `POST` request to `http://localhost:8000/query` with form fields:
     - `question`: your natural language question
     - `top_k` (optional): number of retrieved chunks (default 5)
     - `modality` (optional): filter by `"pdf"`, `"docx"`, `"image"`, `"audio"`

   Example:

   ```bash
   curl -X POST "http://localhost:8000/query" \
     -F "question=What does this document say about the evaluation metric?" \
     -F "top_k=5"
   ```

### How This Fits a Final-Year Project

- **Research aspects**:
  - Compare different embedding models and chunking strategies.
  - Evaluate retrieval quality for different modalities.
  - Experiment with late-fusion or modality-specific re-ranking.
- **Engineering aspects**:
  - Clean architecture with clear layers (ingestion, indexing, RAG).
  - Fully offline setup with local models and storage.
  - Scope to add a simple web UI on top of the FastAPI backend.

>>>>>>> a601abb (Update .gitignore to ignore data and vector DB)

