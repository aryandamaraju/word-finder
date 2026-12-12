"""Caching wrappers so evaluation variants all see the SAME LLM and Datamuse answers.

Without this every variant makes its own LLM calls; the LLM answers differently each time,
so variants are compared on different candidate lists and the noise hides real differences.
"""
from __future__ import annotations


class CachingLLM:
    def __init__(self, inner):
        self.inner, self.cache = inner, {}

    @property
    def last_error(self):
        return getattr(self.inner, "last_error", None)

    @last_error.setter
    def last_error(self, value):
        if hasattr(self.inner, "last_error"):
            self.inner.last_error = value

    def complete(self, system, user, examples=()):
        key = (system, user, tuple(tuple(e) for e in examples))
        if key not in self.cache:
            self.cache[key] = self.inner.complete(system, user, examples)
        return self.cache[key]


class CachingDatamuse:
    def __init__(self, inner):
        self.inner, self.cache = inner, {}

    def words(self, description, sentence=None, first_letters=None, *a, **kw):
        key = (description, sentence, first_letters)
        if key not in self.cache:
            self.cache[key] = self.inner.words(description, sentence, first_letters, *a, **kw)
        return self.cache[key]


def add_caches(finder):
    if finder.llm is not None:
        finder.llm = CachingLLM(finder.llm)
    if finder.datamuse is not None:
        finder.datamuse = CachingDatamuse(finder.datamuse)
    return finder
