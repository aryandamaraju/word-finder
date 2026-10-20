"""Shared data types for the Word Finder pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

POS_NAMES = {"n": "noun", "v": "verb", "a": "adjective", "r": "adverb"}


@dataclass(frozen=True)
class Sense:
    """One dictionary sense of a word (a WordNet synset seen from one lemma)."""

    lemma: str
    pos: str  # n, v, a, r
    gloss: str
    synonyms: tuple = ()
    hypernyms: tuple = ()
    examples: tuple = ()

    def text(self) -> str:
        """Text used when comparing a user description against this sense."""
        return " ".join([self.gloss, *self.synonyms, *self.hypernyms, *self.examples])


@dataclass
class Constraints:
    """What the sentence slot and description require of the answer."""

    pos: Optional[str] = None  # n, v, a, r, or None if unknown
    form: str = "base"  # base, plural, past, gerund, third_person
    first_letters: Optional[str] = None  # allowed first letters, e.g. "abc"
    category: Optional[str] = None  # rough meaning category (free text)


@dataclass
class Candidate:
    word: str
    llm_conf: float = 0.0
    datamuse: float = 0.0  # normalised to 0..1 within a query
    retrieved: float = 0.0
    sources: set = field(default_factory=set)
    # filled in by the rule engine
    sense: Optional[Sense] = None
    passed: bool = True
    rejected_because: Optional[str] = None
    embed_sim: float = 0.0
    rule_score: float = 0.0
    score: float = 0.0
    surface: str = ""
    filled_sentence: str = ""
    explanation: str = ""

    @property
    def source_score(self) -> float:
        return max(self.llm_conf, self.datamuse)


@dataclass
class Question:
    text: str
    options: dict  # option label -> list of candidate words it favours


@dataclass
class Result:
    constraints: Constraints
    ranked: list
    rejected: list
    question: Optional[Question] = None
