import pickle

import numpy as np


class SentenceTransformerEmbedder:
    """Dense embeddings (default: all-MiniLM-L6-v2, 384-dim)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def fit(self, texts):  # dense models need no fitting
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)


class TfidfEmbedder:
    """Sparse lexical baseline; runs fully offline."""

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)

    def fit(self, texts):
        self.vectorizer.fit(texts)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        X = self.vectorizer.transform(texts).toarray().astype(np.float32)
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        return X / np.clip(norms, 1e-12, None)


def get_embedder(name: str):
    if name == "tfidf":
        return TfidfEmbedder()
    return SentenceTransformerEmbedder()


def save_embedder(embedder, path):
    if isinstance(embedder, TfidfEmbedder):
        with open(path, "wb") as f:
            pickle.dump(embedder.vectorizer, f)


def load_embedder(name: str, path):
    if name == "tfidf":
        emb = TfidfEmbedder()
        with open(path, "rb") as f:
            emb.vectorizer = pickle.load(f)
        return emb
    return SentenceTransformerEmbedder()
