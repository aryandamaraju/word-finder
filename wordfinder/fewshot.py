"""Knowledge store of worked prompt examples (few-shot prompting).

Each line of prompt_examples.jsonl is one example for one prompt:
  {"task": "constraints" | "propose" | "explain", "input": {...}, "output": ...}
For each LLM call the k examples most similar to the user's description are
sent as earlier conversation turns, showing the model the exact output format.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import prompts
from .rules import content_words

DEFAULT_PATH = Path(__file__).with_name("prompt_examples.jsonl")


def format_user(task: str, inp: dict) -> str:
    """The user message for an example, built with the same template as a live call."""
    sentence = inp.get("sentence") or "(none)"
    if task == "constraints":
        return prompts.CONSTRAINT_USER.format(description=inp["description"], sentence=sentence)
    if task == "propose":
        return prompts.PROPOSE_USER.format(description=inp["description"], sentence=sentence,
                                           constraints=json.dumps(inp["constraints"]))
    return prompts.EXPLAIN_USER.format(
        word=inp["word"], description=inp["description"], gloss=inp["gloss"],
        synonyms=", ".join(inp["synonyms"]) or "(none)",
        hypernyms=", ".join(inp["hypernyms"]) or "(none)")


class ExampleStore:
    def __init__(self, path=DEFAULT_PATH):
        with open(path, encoding="utf-8") as f:
            self.examples = [json.loads(line) for line in f if line.strip()]

    def turns(self, task: str, query: str, k: int = 3) -> list:
        """[(user, assistant)] pairs for the k examples of ``task`` most similar to ``query``."""
        want = content_words(query)
        pool = [ex for ex in self.examples if ex["task"] == task]
        pool.sort(key=lambda ex: len(want & content_words(ex["input"]["description"])), reverse=True)
        # most similar last, right before the real question
        return [(format_user(task, ex["input"]), json.dumps(ex["output"])) for ex in pool[:k][::-1]]
