import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]

# Where ingested documents and derived artifacts are stored
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
CHUNKS_DIR = DATA_DIR / "chunks"
VECTOR_DB_DIR = DATA_DIR / "vector_db"

for _d in (DATA_DIR, RAW_DIR, CHUNKS_DIR, VECTOR_DB_DIR):
    os.makedirs(_d, exist_ok=True)


# Embedding & model configuration
TEXT_EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# LLM configuration (assumes you run Ollama locally, or adapt to llama-cpp)
LLM_BACKEND = "ollama"  # or "llama_cpp"
LLM_MODEL_NAME = "llama3"  # Adapt to the model you download locally

