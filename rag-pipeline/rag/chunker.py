import re
from dataclasses import dataclass

from .loader import Document


@dataclass
class Chunk:
    text: str
    source: str
    chunk_id: int


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s]


def chunk_documents(docs: list[Document], max_words: int = 120, overlap: int = 1) -> list[Chunk]:
    """Sentence-aware chunking: pack whole sentences up to max_words,
    carrying `overlap` sentences into the next chunk to preserve context."""
    chunks = []
    for doc in docs:
        sentences = split_sentences(doc.text)
        current, count = [], 0
        for sent in sentences:
            n = len(sent.split())
            if current and count + n > max_words:
                chunks.append(Chunk(" ".join(current), doc.source, len(chunks)))
                current = current[-overlap:] if overlap else []
                count = sum(len(s.split()) for s in current)
            current.append(sent)
            count += n
        if current:
            chunks.append(Chunk(" ".join(current), doc.source, len(chunks)))
    return chunks
