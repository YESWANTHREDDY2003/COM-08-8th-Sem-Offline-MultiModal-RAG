from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware

from multimodal_rag.app.config import RAW_DIR
from multimodal_rag.app.ingestion.pdf_loader import load_pdf
from multimodal_rag.app.ingestion.docx_loader import load_docx
from multimodal_rag.app.ingestion.image_loader import load_image_as_text
from multimodal_rag.app.ingestion.audio_loader import load_audio_as_text
from multimodal_rag.app.ingestion.chunking import simple_chunk
from multimodal_rag.app.indexing.vector_store import VectorStore
from multimodal_rag.app.rag.pipeline import RAGPipeline


app = FastAPI(title="Offline Multimodal RAG")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

vector_store = VectorStore()
rag_pipeline = RAGPipeline(vector_store)


@app.post("/ingest")
async def ingest_file(
    file: UploadFile = File(...),
    modality: Optional[Literal["pdf", "docx", "image", "audio"]] = None,
):
    """
    Ingest a file, extract text (directly, via OCR, or via Whisper),
    chunk it, and add to the vector store.
    """
    modality = modality or infer_modality(file.filename)
    raw_path = RAW_DIR / file.filename
    with raw_path.open("wb") as f:
        f.write(await file.read())

    if modality == "pdf":
        texts = load_pdf(raw_path)
    elif modality == "docx":
        texts = load_docx(raw_path)
    elif modality == "image":
        texts = load_image_as_text(raw_path)
    elif modality == "audio":
        texts = load_audio_as_text(raw_path)
    else:
        return {"error": f"Unsupported modality: {modality}"}

    chunks = simple_chunk(
        texts,
        source=str(raw_path),
        modality=modality,
    )
    vector_store.add_chunks(chunks)
    return {
        "status": "ok",
        "filename": file.filename,
        "modality": modality,
        "num_chunks": len(chunks),
    }


def infer_modality(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return "pdf"
    if ext == ".docx":
        return "docx"
    if ext in {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}:
        return "image"
    if ext in {".mp3", ".wav", ".m4a", ".flac"}:
        return "audio"
    return "text"


@app.post("/query")
async def query_rag(
    question: str = Form(...),
    top_k: int = Form(5),
    modality: Optional[str] = Form(None),
):
    """
    Ask a question; the system will perform semantic search over the
    indexed chunks and call the local LLM to produce an answer.
    """
    result = rag_pipeline.answer_question(
        question=question,
        top_k=top_k,
        modality=modality or None,
    )
    return result


@app.get("/health")
async def health():
    return {"status": "ok"}

