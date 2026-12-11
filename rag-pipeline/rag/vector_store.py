import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .chunker import Chunk


class VectorStore:
    """In-memory cosine-similarity index over L2-normalised embeddings."""

    def __init__(self, embeddings: np.ndarray, chunks: list[Chunk]):
        self.embeddings = embeddings
        self.chunks = chunks

    def search(self, query_vec: np.ndarray, k: int = 4) -> list[tuple[Chunk, float]]:
        scores = self.embeddings @ query_vec
        top = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in top]

    def save(self, folder: str):
        Path(folder).mkdir(parents=True, exist_ok=True)
        np.save(Path(folder) / "embeddings.npy", self.embeddings)
        with open(Path(folder) / "chunks.json", "w") as f:
            json.dump([asdict(c) for c in self.chunks], f, indent=1)

    @classmethod
    def load(cls, folder: str) -> "VectorStore":
        emb = np.load(Path(folder) / "embeddings.npy")
        with open(Path(folder) / "chunks.json") as f:
            chunks = [Chunk(**c) for c in json.load(f)]
        return cls(emb, chunks)
