"""Document loading, chunking, retrieval and LLM calls for the Document Q&A app.

Kept free of Streamlit so it can be tested on its own.
"""
from __future__ import annotations

import io
import json
import math
import re
import time
from collections import Counter
from typing import Iterator

import requests

# ---------------------------------------------------------------------------
# 1. Text extraction
# ---------------------------------------------------------------------------
SUPPORTED_TYPES = ["txt", "md", "pdf", "docx", "html", "htm"]


def extract_text(filename: str, data: bytes) -> str:
    """Return the plain text of an uploaded file, chosen by file extension."""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if ext in ("txt", "md"):
        return _decode(data)

    if ext == "pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        pages = [(p.extract_text() or "") for p in reader.pages]
        return "\n\n".join(pages)

    if ext == "docx":
        import docx

        doc = docx.Document(io.BytesIO(data))
        parts = [p.text for p in doc.paragraphs]
        for table in doc.tables:  # tables are not part of doc.paragraphs
            for row in table.rows:
                parts.append(" | ".join(cell.text.strip() for cell in row.cells))
        return "\n".join(parts)

    if ext in ("html", "htm"):
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(_decode(data), "html.parser")
        for tag in soup(["script", "style", "noscript", "head"]):
            tag.decompose()
        return soup.get_text(separator="\n")

    raise ValueError(
        f"Unsupported file type '.{ext}'. Please upload one of: "
        + ", ".join(SUPPORTED_TYPES)
    )


def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="ignore")


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------------------
# 2. Chunking + retrieval (BM25, no extra dependencies)
# ---------------------------------------------------------------------------
_WORD = re.compile(r"[a-z0-9]+")
_STOP = set(
    "a an and are as at be by for from has have how i in is it its of on or "
    "that the this to was were what when where which who why will with you".split()
)


def _tokens(text: str) -> list[str]:
    return [t for t in _WORD.findall(text.lower()) if t not in _STOP]


def chunk_text(text: str, chunk_words: int = 250, overlap: int = 50) -> list[str]:
    """Split text into overlapping windows of roughly `chunk_words` words."""
    words = text.split()
    if not words:
        return []
    step = max(1, chunk_words - overlap)
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + chunk_words]))
        if start + chunk_words >= len(words):
            break
    return chunks


def retrieve(question: str, chunks: list[str], k: int = 4) -> list[str]:
    """Return the k chunks most relevant to the question (BM25), in document order."""
    if len(chunks) <= k:
        return chunks
    k1, b = 1.5, 0.75
    docs = [_tokens(c) for c in chunks]
    avg_len = sum(len(d) for d in docs) / len(docs) or 1
    df = Counter(t for d in docs for t in set(d))
    n = len(docs)
    q_terms = set(_tokens(question))

    scores = []
    for i, d in enumerate(docs):
        tf = Counter(d)
        s = 0.0
        for t in q_terms:
            if t not in tf:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / avg_len))
        scores.append((s, i))

    top = sorted(scores, reverse=True)[:k]
    if all(s == 0 for s, _ in top):  # no keyword overlap: fall back to the opening
        return chunks[:k]
    return [chunks[i] for i in sorted(i for _, i in top)]


# ---------------------------------------------------------------------------
# 3. Prompt construction
# ---------------------------------------------------------------------------
SYSTEM_WITH_DOC = (
    "You are a helpful assistant that answers questions using the document "
    "excerpts provided. Base your answer on the excerpts. If they do not contain "
    "the answer, say so clearly, then give your best general answer and label it "
    "as general knowledge. Be concise."
)
SYSTEM_NO_DOC = "You are a helpful, concise assistant. Answer the user's question directly."


def build_messages(question: str, context_chunks: list[str] | None) -> list[dict]:
    if not context_chunks:
        return [
            {"role": "system", "content": SYSTEM_NO_DOC},
            {"role": "user", "content": question},
        ]
    context = "\n\n".join(
        f"[Excerpt {i}]\n{c}" for i, c in enumerate(context_chunks, start=1)
    )
    return [
        {"role": "system", "content": SYSTEM_WITH_DOC},
        {
            "role": "user",
            "content": f"Document excerpts:\n{context}\n\nQuestion: {question}",
        },
    ]


# ---------------------------------------------------------------------------
# 4. LLM call (any OpenAI-compatible server: Ollama, vLLM, LM Studio, llama.cpp)
# ---------------------------------------------------------------------------
def list_models(base_url: str, api_key: str = "ollama", timeout: float = 5) -> list[str]:
    r = requests.get(
        f"{base_url.rstrip('/')}/models",
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=timeout,
    )
    r.raise_for_status()
    return sorted(m["id"] for m in r.json().get("data", []))


def stream_chat(
    base_url: str,
    model: str,
    messages: list[dict],
    temperature: float = 0.2,
    api_key: str = "ollama",
    timeout: float = 300,
) -> Iterator[str]:
    """Yield the answer piece by piece from an OpenAI-compatible /chat/completions."""
    resp = requests.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "stream": True,
        },
        stream=True,
        timeout=timeout,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"LLM server returned {resp.status_code}: {resp.text[:300]}")
    for raw in resp.iter_lines():
        # Decode ourselves: servers often omit the charset, and requests would
        # then hand back bytes even with decode_unicode=True.
        line = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
        if not line or not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        delta = json.loads(payload)["choices"][0].get("delta", {})
        if delta.get("content"):
            yield delta["content"]


def chat(
    base_url: str,
    model: str,
    messages: list[dict],
    temperature: float = 0.0,
    api_key: str = "ollama",
    json_mode: bool = False,
    timeout: float = 600,
) -> str:
    """Non-streaming call that returns the full reply (used for structured extraction)."""
    body = {"model": model, "messages": messages, "temperature": temperature}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    for attempt in range(5):
        resp = requests.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json=body,
            timeout=timeout,
        )
        if resp.status_code != 429:  # hosted free tiers rate-limit: back off and retry
            break
        wait = float(resp.headers.get("retry-after", 2 ** attempt))
        time.sleep(min(wait, 30))
    if resp.status_code != 200:
        raise RuntimeError(f"LLM server returned {resp.status_code}: {resp.text[:300]}")
    return resp.json()["choices"][0]["message"]["content"]
