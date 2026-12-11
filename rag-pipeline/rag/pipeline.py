from pathlib import Path

from .chunker import chunk_documents
from .embedder import get_embedder, load_embedder, save_embedder
from .generator import generate
from .loader import load_documents
from .vector_store import VectorStore


class RAGPipeline:
    def __init__(self, index_dir: str = "index", embedder: str = "minilm"):
        self.index_dir = index_dir
        self.embedder_name = embedder
        self.embedder = None
        self.store = None

    def ingest(self, docs_dir: str, max_words: int = 60) -> int:
        chunks = chunk_documents(load_documents(docs_dir), max_words=max_words)
        texts = [c.text for c in chunks]
        self.embedder = get_embedder(self.embedder_name).fit(texts)
        self.store = VectorStore(self.embedder.encode(texts), chunks)
        self.store.save(self.index_dir)
        save_embedder(self.embedder, Path(self.index_dir) / "tfidf.pkl")
        return len(chunks)

    def load(self):
        self.store = VectorStore.load(self.index_dir)
        self.embedder = load_embedder(self.embedder_name, Path(self.index_dir) / "tfidf.pkl")
        return self

    def retrieve(self, question: str, k: int = 4):
        return self.store.search(self.embedder.encode([question])[0], k=k)

    def ask(self, question: str, k: int = 4) -> dict:
        hits = self.retrieve(question, k)
        return {
            "answer": generate(question, hits),
            "sources": [{"source": c.source, "score": round(s, 3), "text": c.text} for c, s in hits],
        }
