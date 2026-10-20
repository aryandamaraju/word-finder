"""Embedding back ends and the retrieval index over dictionary definitions.

The default TF-IDF embedder needs no model download. Swap in
SentenceTransformerEmbedder for dense embeddings once the team picks a model.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def _dense(m) -> np.ndarray:
    return m.toarray() if hasattr(m, "toarray") else np.asarray(m)


class Embedder:
    def fit(self, texts: Sequence[str]) -> None:  # optional for dense models
        pass

    def encode(self, texts: Sequence[str]):
        raise NotImplementedError


class TfidfEmbedder(Embedder):
    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                    sublinear_tf=True)
        self._fitted = False

    def fit(self, texts):
        self._vec.fit(list(texts))
        self._fitted = True

    def encode(self, texts):
        if not self._fitted:
            raise RuntimeError("TfidfEmbedder must be fit() before encode()")
        return self._vec.transform(list(texts))  # rows are L2-normalised


class SentenceTransformerEmbedder(Embedder):
    """Dense embeddings (requires `pip install sentence-transformers`)."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)

    def encode(self, texts):
        return self._model.encode(list(texts), normalize_embeddings=True)


def cosine_to_query(matrix, query) -> np.ndarray:
    """Cosine similarity of each row of ``matrix`` to a single ``query`` row."""
    scores = matrix @ query.T
    return np.asarray(_dense(scores)).ravel()


class DefinitionIndex:
    """Nearest-definition search used as the retrieval (RAG) candidate source."""

    def __init__(self, lexicon, embedder: Embedder):
        self.embedder = embedder
        self.entries = list(lexicon.all_senses())
        texts = [" ".join([s.gloss, *s.synonyms]) for s in self.entries]
        embedder.fit(texts)
        self.matrix = embedder.encode(texts)
        self._pos = np.array([s.pos for s in self.entries])
        self._first = np.array([s.lemma[:1] for s in self.entries])

    def search(self, query: str, k: int = 15, pos: Optional[str] = None,
               first_letters: Optional[str] = None, exclude: Sequence[str] = ()):
        sims = cosine_to_query(self.matrix, self.embedder.encode([query]))
        mask = np.ones(len(self.entries), dtype=bool)
        if pos:
            mask &= self._pos == pos
        if first_letters:
            mask &= np.isin(self._first, list(first_letters))
        sims = np.where(mask, sims, -1.0)
        order = np.argsort(-sims)[: max(k * 8, 50)]
        skip = {e.lower() for e in exclude}
        out, seen = [], set()
        for i in order:
            if sims[i] <= 0:
                break
            s = self.entries[i]
            if s.lemma in seen or s.lemma in skip:
                continue
            seen.add(s.lemma)
            out.append((s, float(sims[i])))
            if len(out) >= k:
                break
        return out
