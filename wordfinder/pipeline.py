"""The Word Finder pipeline: constraints -> candidates -> rules -> rerank -> explain."""
from __future__ import annotations

import re
import threading
from typing import Optional

from .datamuse import DatamuseClient
from .embeddings import DefinitionIndex, Embedder
from .explain import explain
from .fewshot import ExampleStore
from .lexicon import Lexicon
from .llm import LLM, extract_constraints, propose_candidates
from .morphology import inflect
from .ranking import Weights, apply_answer, clarifying_question, rank, source_score
from .rules import RuleEngine
from .types import Candidate, Result

# A result is explained only if its score is at least this fraction of the top result's score.
EXPLAIN_FRACTION = 0.6

BLANK_RE = re.compile(r"_{2,}")

# The four systems compared in the evaluation (see eval/run_eval.py).
VARIANTS = {
    "llm_only": dict(use_datamuse=False, use_retrieval=False, use_rules=False),
    "llm_datamuse": dict(use_datamuse=True, use_retrieval=False, use_rules=False),
    "llm_wordnet": dict(use_datamuse=False, use_retrieval=True, use_rules=True),
    "full": dict(use_datamuse=True, use_retrieval=True, use_rules=True),
}


def fill_blank(sentence: Optional[str], word: str) -> str:
    if not sentence:
        return ""
    return BLANK_RE.sub(word, sentence, count=1)


class WordFinder:
    def __init__(self, lexicon: Lexicon, embedder: Embedder, llm: Optional[LLM] = None,
                 datamuse: Optional[DatamuseClient] = None, index: Optional[DefinitionIndex] = None,
                 weights: Weights = Weights(), top_n: int = 5):
        self.lexicon, self.embedder, self.llm = lexicon, embedder, llm
        self.datamuse, self._index, self.weights, self.top_n = datamuse, index, weights, top_n
        self.rules = RuleEngine(lexicon, embedder)
        self._index_lock = threading.Lock()
        self.examples = ExampleStore()  # few-shot examples for every LLM prompt

    @property
    def index(self) -> DefinitionIndex:
        if self._index is None:  # built lazily: embedding all definitions takes a while
            with self._index_lock:  # concurrent first requests must not build it twice
                if self._index is None:
                    self._index = DefinitionIndex(self.lexicon, self.embedder)
        return self._index

    def find(self, description: str, sentence: Optional[str] = None, use_llm: bool = True,
             use_datamuse: bool = True, use_retrieval: bool = True, use_rules: bool = True,
             exclude_from_retrieval=(), explain_results: bool = True) -> Result:
        llm = self.llm if use_llm else None
        if llm is not None and hasattr(llm, "last_error"):
            llm.last_error = None
        if use_rules or use_retrieval:
            self.index  # builds the index once; this also fits the embedder the rules rely on
        query = f"{description} {sentence or ''}"
        constraints = extract_constraints(llm, description, sentence,
                                          self.examples.turns("constraints", query))

        cands: dict = {}

        def get(word: str) -> Candidate:
            return cands.setdefault(word, Candidate(word=word))

        llm_raw = list(propose_candidates(llm, description, sentence, constraints,
                                          examples=self.examples.turns("propose", query)))
        warnings = []
        if getattr(llm, "last_error", None):
            warnings.append(f"The LLM call failed, so results come from Datamuse and WordNet only ({llm.last_error})")
        for word, conf in llm_raw:
            c = get(word)
            c.llm_conf = max(c.llm_conf, conf)
            c.sources.add("llm")
        if use_datamuse and self.datamuse is not None:
            hits = self.datamuse.words(description, sentence, constraints.first_letters)
            top = max((s for _, s in hits), default=1.0) or 1.0
            for word, score in hits:
                c = get(word)
                c.datamuse = max(c.datamuse, score / top)
                c.sources.add("datamuse")
        if use_retrieval:
            for sense, sim in self.index.search(
                    description, pos=constraints.pos, first_letters=constraints.first_letters,
                    exclude=exclude_from_retrieval):
                c = get(sense.lemma)
                c.retrieved = max(c.retrieved, sim)
                c.sources.add("retrieval")

        pool = list(cands.values())
        rejected = []
        if use_rules:
            checked = [self.rules.check(c, description, constraints) for c in pool]
            rejected = [c for c in checked if not c.passed]
            pool = [c for c in checked if c.passed]
            ranked = rank(pool, self.weights)
        else:  # ablation: no symbolic layer, order by candidate-source confidence only
            for c in pool:
                c.score = source_score(c, self.weights)
            ranked = sorted(pool, key=lambda c: -c.score)

        ranked = ranked[: max(self.top_n, 10)]
        explain_shots = self.examples.turns("explain", query)
        top_score = ranked[0].score if ranked else 0.0
        for i, c in enumerate(ranked[: self.top_n]):
            if c.sense is not None:
                c.surface = inflect(c.sense.lemma, c.sense.pos, constraints.form)
                # Weak matches get no explanation: the LLM would only describe why they do not fit.
                if explain_results and (i == 0 or c.score >= EXPLAIN_FRACTION * top_score):
                    c.explanation = explain(llm, description, c.sense, explain_shots)
            else:
                c.surface = c.word
            c.filled_sentence = fill_blank(sentence, c.surface)
        question = clarifying_question(ranked) if use_rules else None
        return Result(constraints=constraints, ranked=ranked, rejected=rejected, question=question,
                      llm_raw=llm_raw, warnings=warnings)

    def answer(self, result: Result, option: str) -> Result:
        """Re-rank after the user answers the clarifying question."""
        if result.question:
            result.ranked = apply_answer(result.ranked, result.question, option)
            result.question = None
        return result
