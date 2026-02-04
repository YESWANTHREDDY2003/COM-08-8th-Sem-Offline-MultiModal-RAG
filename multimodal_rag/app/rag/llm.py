import subprocess
from textwrap import dedent
from typing import List

from multimodal_rag.app.config import LLM_BACKEND, LLM_MODEL_NAME


def _call_ollama(prompt: str) -> str:
    """
    Very simple wrapper around `ollama run`.
    Assumes you have installed Ollama and pulled the model:
      ollama pull llama3
    """
    result = subprocess.run(
        ["ollama", "run", LLM_MODEL_NAME],
        input=prompt.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Ollama error: {result.stderr.decode('utf-8')}")
    return result.stdout.decode("utf-8")


def generate_answer(question: str, contexts: List[str]) -> str:
    """
    Combine retrieved chunks and question, then call a local LLM.
    For now we implement only the Ollama path to keep it simple.
    """
    context_block = "\n\n".join(
        [f"[{i+1}] {c}" for i, c in enumerate(contexts)]
    ) or "No context available."

    prompt = dedent(
        f"""
        You are a helpful assistant answering questions based ONLY on the context below.

        Context:
        {context_block}

        Question: {question}

        Instructions:
        - Use only the given context; if it is insufficient, say you don't know.
        - When possible, mention which context snippets you used by their index.

        Answer:
        """
    ).strip()

    if LLM_BACKEND == "ollama":
        return _call_ollama(prompt)
    else:
        raise NotImplementedError(
            f"LLM backend '{LLM_BACKEND}' is not implemented yet."
        )

