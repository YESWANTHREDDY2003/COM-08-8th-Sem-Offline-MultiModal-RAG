import io
from pathlib import Path
from typing import Literal, Optional

import streamlit as st

from multimodal_rag.app.config import RAW_DIR
from multimodal_rag.app.ingestion.pdf_loader import load_pdf
from multimodal_rag.app.ingestion.docx_loader import load_docx
from multimodal_rag.app.ingestion.image_loader import load_image_as_text
from multimodal_rag.app.ingestion.audio_loader import load_audio_as_text
from multimodal_rag.app.ingestion.chunking import simple_chunk
from multimodal_rag.app.indexing.vector_store import VectorStore
from multimodal_rag.app.rag.pipeline import RAGPipeline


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


@st.cache_resource
def get_vector_store() -> VectorStore:
    return VectorStore()


@st.cache_resource
def get_rag_pipeline() -> RAGPipeline:
    # Create a single cached RAGPipeline instance that internally
    # creates and owns its own Retriever and VectorStore.
    return RAGPipeline()


def ingest_uploaded_file(file, modality: Optional[Literal["pdf", "docx", "image", "audio"]]):
    """
    Ingest an uploaded file into the vector store.

    If the user-selected modality conflicts with what we can infer from the
    file extension (e.g. forcing 'image' for a '.docx' file), we fall back
    to the inferred modality and show a warning instead of crashing.
    """
    inferred_modality = infer_modality(file.name)

    # If no explicit override, or something unexpected like "auto", use inferred.
    if modality is None:
        modality = inferred_modality
    else:
        # Protect against impossible overrides such as treating a DOCX as an image.
        # We only respect overrides when the inferred modality is "text" (unknown),
        # otherwise we fall back to the safe inferred modality.
        if inferred_modality != "text" and modality != inferred_modality:
            st.warning(
                f"Requested modality '{modality}' is incompatible with file "
                f"'{file.name}' (detected as '{inferred_modality}'). "
                f"Using '{inferred_modality}' instead."
            )
            modality = inferred_modality
    raw_path = RAW_DIR / file.name
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with raw_path.open("wb") as f:
        f.write(file.getbuffer())

    if modality == "pdf":
        texts = load_pdf(raw_path)
    elif modality == "docx":
        texts = load_docx(raw_path)
    elif modality == "image":
        texts = load_image_as_text(raw_path)
    elif modality == "audio":
        texts = load_audio_as_text(raw_path)
    else:
        st.error(f"Unsupported modality: {modality}")
        return 0

    # If no text could be extracted (e.g. empty document or OCR failure),
    # skip indexing gracefully instead of sending empty embeddings to Chroma.
    if not texts:
        st.warning(
            f"No text was extracted from `{file.name}` (modality: {modality}). "
            "Skipping indexing for this file."
        )
        return 0

    chunks = simple_chunk(texts, source=str(raw_path), modality=modality)
    if not chunks:
        st.warning(
            f"Chunking produced no chunks for `{file.name}`. "
            "Nothing was added to the vector store."
        )
        return 0

    vs = get_vector_store()
    vs.add_chunks(chunks)
    return len(chunks)


def main():
    st.set_page_config(page_title="Offline Multimodal RAG", layout="wide")
    st.title("Offline Multimodal RAG ")
    st.write(
        "Upload PDFs, DOCX, images, or audio, then ask questions over your private data. "
        "All processing runs locally (embeddings, vector DB, LLM via Ollama)."
    )

    vs = get_vector_store()
    rag = get_rag_pipeline()

    with st.sidebar:
        st.header("Ingest documents")
        uploaded_files = st.file_uploader(
            "Upload files",
            type=["pdf", "docx", "png", "jpg", "jpeg", "bmp", "tiff", "mp3", "wav", "m4a", "flac"],
            accept_multiple_files=True,
        )
        modality_override = st.selectbox(
            "Force modality (optional)",
            options=["auto", "pdf", "docx", "image", "audio"],
            index=0,
        )

        if uploaded_files and st.button("Ingest selected files"):
            total_chunks = 0
            for f in uploaded_files:
                mod = None if modality_override == "auto" else modality_override
                with st.spinner(f"Ingesting {f.name} as {mod or 'auto'}..."):
                    n = ingest_uploaded_file(f, mod)  # type: ignore[arg-type]
                    total_chunks += n
                    st.success(f"Ingested {f.name} into {n} chunks.")
            st.info(f"Total new chunks added: {total_chunks}")

    st.header("Ask a question")
    question = st.text_input("Your question")
    col1, col2, col3 = st.columns(3)
    with col1:
        top_k = st.number_input("Top-k passages", min_value=1, max_value=20, value=5, step=1)
    with col2:
        modality_filter = st.selectbox(
            "Filter by modality (optional)",
            options=["all", "pdf", "docx", "image", "audio"],
            index=0,
        )
    with col3:
        run_btn = st.button("Run RAG")

    if run_btn and question.strip():
        mod = None if modality_filter == "all" else modality_filter
        with st.spinner("Retrieving and generating answer (local LLM)..."):
            result = rag.answer_question(question=question, top_k=int(top_k), modality=mod)
        st.subheader("Answer")
        st.write(result["answer"])

        st.subheader("Retrieved contexts")
        for i, ctx in enumerate(result["contexts"], start=1):
            meta = ctx.get("metadata", {}) or {}
            st.markdown(f"**Context {i}**  \n"
                        f"Source: `{meta.get('source', '')}`  \n"
                        f"Modality: `{meta.get('modality', '')}`")
            st.write(ctx["text"])
            st.markdown("---")


if __name__ == "__main__":
    main()

