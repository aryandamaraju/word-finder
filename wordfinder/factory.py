"""Build a WordFinder from the environment (used by the CLI and web app)."""
from __future__ import annotations

import os

from .datamuse import DatamuseClient
from .embeddings import TfidfEmbedder
from .lexicon import WordNetLexicon
from .pipeline import WordFinder


def build_finder(use_llm: bool = True, use_datamuse: bool = True) -> WordFinder:
    llm = None
    if use_llm and os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("WORDFINDER_MODEL"):
        from .llm import AnthropicLLM

        llm = AnthropicLLM()
    return WordFinder(
        lexicon=WordNetLexicon(),
        embedder=TfidfEmbedder(),
        llm=llm,
        datamuse=DatamuseClient() if use_datamuse else None,
    )
