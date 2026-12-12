"""Reranking and clarifying questions."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .types import POS_NAMES, Candidate, Question


@dataclass
class Weights:
    """Scoring weights.

    Design (from the failure analysis in eval/diagnose.py): the LLM proposes, the WordNet rules
    verify, and retrieval/Datamuse backfill. Words the LLM proposed and the rules accepted come
    first, in the LLM's own confidence order (``rule`` is only a tiebreak, too small to flip two
    different confidences). Words only Datamuse/retrieval found come after them, ranked by the
    balanced ``NO_LLM_WEIGHTS``. When the LLM gives nothing, everything uses ``NO_LLM_WEIGHTS``.
    So the full pipeline only differs from the LLM alone where a rule rejects a word.
    """

    source: float = 1.0  # LLM confidence for LLM words
    embed: float = 0.0
    rule: float = 0.01  # tiebreak only (confidences differ by >= 0.05)
    datamuse_alone: float = 0.0
    llm_bonus: float = 1.0  # puts every accepted LLM word above every backfill word


# Used for backfill words, and for everything when the LLM produced nothing.
NO_LLM_WEIGHTS = Weights(source=0.3, embed=0.4, rule=0.3, datamuse_alone=0.5, llm_bonus=0.0)


def source_score(c: Candidate, w: Weights = Weights()) -> float:
    if "llm" in c.sources:
        return c.llm_conf  # Datamuse never overrides the LLM's own confidence
    corroborated = len(c.sources) > 1
    return c.datamuse * (1.0 if corroborated else w.datamuse_alone)


def _score(c: Candidate, w: Weights) -> float:
    return (w.llm_bonus * ("llm" in c.sources) + w.source * source_score(c, w)
            + w.embed * c.embed_sim + w.rule * c.rule_score)


def rank(cands: list, w: Weights = Weights()) -> list:
    has_llm = any("llm" in c.sources for c in cands)
    for c in cands:
        c.score = _score(c, w if (has_llm and "llm" in c.sources) else NO_LLM_WEIGHTS)
    # stable sort: equal scores keep insertion order, which is the LLM's own list order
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
