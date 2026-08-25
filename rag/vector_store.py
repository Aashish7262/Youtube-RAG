"""
A tiny, dependency-light vector store. For a single video's transcript we're
talking about tens to a couple hundred chunks, so a plain numpy cosine
similarity search is both fast enough and avoids native-build headaches
(e.g. faiss) so the project "just runs" anywhere.
"""
import numpy as np


class SimpleVectorStore:
    def __init__(self):
        self._embeddings: np.ndarray | None = None
        self._metadatas: list[dict] = []

    def add(self, embeddings: list[list[float]], metadatas: list[dict]):
        arr = np.array(embeddings, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1e-10
        arr = arr / norms

        if self._embeddings is None:
            self._embeddings = arr
        else:
            self._embeddings = np.vstack([self._embeddings, arr])
        self._metadatas.extend(metadatas)

    def search(self, query_embedding: list[float], top_k: int = 5):
        if self._embeddings is None or not self._metadatas:
            return []
        q = np.array(query_embedding, dtype=np.float32)
        q_norm = np.linalg.norm(q)
        if q_norm == 0:
            q_norm = 1e-10
        q = q / q_norm

        sims = self._embeddings @ q
        top_k = min(top_k, len(self._metadatas))
        top_idx = np.argsort(-sims)[:top_k]
        return [(self._metadatas[i], float(sims[i])) for i in top_idx]

    def __len__(self):
        return len(self._metadatas)
