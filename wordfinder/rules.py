"""WordNet rule engine: the symbolic layer.

Rules, applied to every candidate:
  1. real_word   - the word must exist in the lexicon
  2. first_letter- it must start with an allowed letter, if the user gave one
  3. pos_fit     - it must have a sense with the part of speech the slot needs
  4. relation    - among the allowed senses, pick the one closest to the
                   description and score how well its WordNet facts
                   (definition, synonyms, hypernyms) cover the description
"""
from __future__ import annotations

import re

import numpy as np

from .embeddings import cosine_to_query
from .types import POS_NAMES, Candidate, Constraints

STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "is", "it", "that", "this",
    "with", "when", "who", "which", "what", "word", "something", "someone", "thing", "starts",
    "begins", "letter", "about", "from", "you", "your", "are", "was", "be", "can", "know",
}


def content_words(text: str) -> set:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 3 and w not in STOPWORDS}


class RuleEngine:
    def __init__(self, lexicon, embedder):
        self.lexicon = lexicon
        self.embedder = embedder

    @staticmethod
    def _stem(w: str) -> str:
        return w[:5]  # crude prefix stem: "heights"/"height", "fearing"/"fear"

    def overlap(self, description: str, sense) -> float:
        """Share of the description's content words found in the sense's WordNet facts."""
        want = {self._stem(w) for w in content_words(description)}
        if not want:
            return 0.0
        have = {self._stem(w) for w in content_words(sense.text())}
        return min(1.0, 2.0 * len(want & have) / len(want))

    def check(self, cand: Candidate, description: str, constraints: Constraints) -> Candidate:
        senses = self.lookup(cand.word)
        if not senses:
            return self._reject(cand, "not a word in the lexicon")
        lemma = senses[0].lemma
        if constraints.first_letters and lemma[:1] not in constraints.first_letters:
            return self._reject(cand, f"does not start with one of '{constraints.first_letters}'")
        allowed = [s for s in senses if constraints.pos is None or s.pos == constraints.pos]
        pos_exact = bool(allowed)
        if not allowed and constraints.pos in ("a", "r"):
            # Adjective and adverb slots are easily confused ("wrapped it very ___" takes an
            # adverb, "was very ___" an adjective), so accept the other one with a lower score.
            other = "r" if constraints.pos == "a" else "a"
            allowed = [s for s in senses if s.pos == other]
        if not allowed:
            need = POS_NAMES.get(constraints.pos, constraints.pos)
            return self._reject(cand, f"has no {need} sense, but the sentence needs one")
        q = self.embedder.encode([description])
        m = self.embedder.encode([s.text() for s in allowed])
        sims = cosine_to_query(m, q)
        best = int(np.argmax(sims))
        cand.sense = allowed[best]
        cand.embed_sim = float(max(0.0, sims[best]))
        pos_match = (1.0 if pos_exact else 0.25) if constraints.pos else 0.5
        cand.rule_score = 0.5 * pos_match + 0.5 * self.overlap(description, cand.sense)
        cand.passed = True
        return cand

    def lookup(self, word: str):
        return self.lexicon.lookup(word)

    @staticmethod
    def _reject(cand: Candidate, reason: str) -> Candidate:
        cand.passed, cand.rejected_because = False, reason
        return cand
