"""Reranking and clarifying questions."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .types import POS_NAMES, Candidate, Question


@dataclass
class Weights:
    source: float = 0.3  # best of LLM confidence and Datamuse score
    embed: float = 0.4  # similarity of description to the chosen WordNet sense
    rule: float = 0.3  # rule-engine score (POS fit + relation overlap)


def rank(cands: list, w: Weights = Weights()) -> list:
    for c in cands:
        c.score = w.source * c.source_score + w.embed * c.embed_sim + w.rule * c.rule_score
    return sorted(cands, key=lambda c: -c.score)


def _group(cands, key):
    groups: dict = {}
    for c in cands:
        k = key(c)
        if k:
            groups.setdefault(k, []).append(c.word)
    return groups


def clarifying_question(ranked: list, margin: float = 0.05, k: int = 4) -> Optional[Question]:
    """Ask one question that separates the top candidates when the top two are nearly tied."""
    if len(ranked) < 2 or ranked[0].score - ranked[1].score > margin:
        return None
    top = [c for c in ranked[:k] if c.sense is not None]
    by_pos = _group(top, lambda c: POS_NAMES.get(c.sense.pos))
    if len(by_pos) >= 2:
        labels = list(by_pos)
        return Question("Is the word " + " or ".join(f"a {l}" for l in labels) + "?", by_pos)
    by_kind = _group(top, lambda c: c.sense.hypernyms[0] if c.sense.hypernyms else None)
    if len(by_kind) >= 2:
        options = {f"a kind of {h}": words for h, words in by_kind.items()}
        return Question("Is it " + " or ".join(options) + "?", options)
    return None


def apply_answer(ranked: list, question: Question, option: str, boost: float = 0.25) -> list:
    favoured = set(question.options.get(option, []))
    for c in ranked:
        if c.word in favoured:
            c.score += boost
    return sorted(ranked, key=lambda c: -c.score)
