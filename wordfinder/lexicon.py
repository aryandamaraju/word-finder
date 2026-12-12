"""Lexicon back ends: real WordNet (via NLTK) and a small in-memory one for tests."""
from __future__ import annotations

import threading
from typing import Iterable, Iterator, Optional

from .morphology import lemma_guesses
from .types import Sense


class Lexicon:
    """Interface the rule engine and index rely on."""

    def senses(self, lemma: str, pos: Optional[str] = None) -> list:
        raise NotImplementedError

    def all_senses(self) -> Iterator[Sense]:
        raise NotImplementedError

    def lookup(self, surface: str, pos: Optional[str] = None) -> list:
        """Senses for a surface word, trying plausible base forms in order."""
        for guess in lemma_guesses(surface):
            found = self.senses(guess, pos)
            if found:
                return found
        return []


class InMemoryLexicon(Lexicon):
    def __init__(self, senses: Iterable[Sense]):
        self._all = list(senses)
        self._by_lemma: dict = {}
        for s in self._all:
            self._by_lemma.setdefault(s.lemma.lower(), []).append(s)

    def senses(self, lemma, pos=None):
        out = self._by_lemma.get(lemma.lower(), [])
        return [s for s in out if pos is None or s.pos == pos]

    def all_senses(self):
        return iter(self._all)


class WordNetLexicon(Lexicon):
    """WordNet 3.0 through NLTK. Downloads the corpus on first use."""

    _POS = {"n": "n", "v": "v", "a": "a", "s": "a", "r": "r"}
    # NLTK's lazy corpus loader is not thread-safe on first use, so every load goes through this lock.
    _load_lock = threading.Lock()

    def __init__(self):
        import nltk
        from nltk.corpus import wordnet as wn

        with self._load_lock:
            try:
                wn.synsets("dog")
            except LookupError:
                nltk.download("wordnet", quiet=True)
                nltk.download("omw-1.4", quiet=True)
                wn.synsets("dog")
        self._wn = wn

    def _sense(self, lemma: str, ss) -> Sense:
        low = lemma.lower()
        return Sense(
            lemma=low,
            pos=self._POS[ss.pos()],
            gloss=ss.definition(),
            synonyms=tuple(n.replace("_", " ") for n in ss.lemma_names() if n.lower() != low),
            hypernyms=tuple(h.lemma_names()[0].replace("_", " ") for h in ss.hypernyms()),
            examples=tuple(ss.examples()[:2]),
        )

    def senses(self, lemma, pos=None):
        wn_pos = None if pos is None else {"n": "n", "v": "v", "a": "a", "r": "r"}[pos]
        synsets = self._wn.synsets(lemma.replace(" ", "_"), pos=wn_pos)
        return [self._sense(lemma, ss) for ss in synsets]

    def all_senses(self):
        for ss in self._wn.all_synsets():
            for name in ss.lemma_names():
                if "_" in name:  # single-word answers only
                    continue
                yield self._sense(name, ss)
