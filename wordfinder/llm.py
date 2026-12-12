"""LLM access: constraint extraction and candidate proposal.

The LLM is optional. Without one, constraints come from simple heuristics and
the LLM candidate source is skipped, so the rest of the pipeline still runs.
"""
from __future__ import annotations

import json
import os
import re
from typing import Optional

from . import prompts
from .types import Constraints

DETERMINERS = {"a", "an", "the", "her", "his", "their", "my", "our", "your", "its", "this", "that"}
BE_FORMS = {"is", "was", "are", "were", "be", "been", "being"}
LINKING_VERBS = {
    "feel", "feels", "felt", "feeling",
    "seem", "seems", "seemed", "seeming",
    "look", "looks", "looked", "looking",
    "sound", "sounds", "sounded", "sounding",
    "appear", "appears", "appeared", "appearing",
    "taste", "tastes", "tasted", "tasting",
    "smell", "smells", "smelled", "smelling",
}
INTENSIFIERS = {"very", "quite", "so", "too", "really", "extremely", "rather"}
BLANK_RE = re.compile(r"_{2,}")
LETTER_RE = re.compile(
    # "starts with s", "starts with a-c", "begins with the letter s",
    # "starts with a letter from b to d", "starts with a letter between b and d"
    r"\b(?:starts?|begins?|starting|beginning)\s+with\s+"
    r"(?:(?:a|an|one\s+of\s+the)\s+letters?\s+(?:from\s+|between\s+|in\s+)?)?"
    r"(?:the\s+)?(?:letters?\s+)?(?:an?\s+(?=[a-z]\b))?([a-z])\b(?:\s*(?:-|to|and|through|thru)\s*([a-z])\b)?",
    re.IGNORECASE,
)


class LLM:
    def complete(self, system: str, user: str, examples=()) -> str:
        """``examples`` are (user, assistant) few-shot pairs sent before ``user``."""
        raise NotImplementedError


class OpenAILLM(LLM):
    """Calls the OpenAI API. Set OPENAI_API_KEY and WORDFINDER_MODEL."""

    def __init__(self, model: Optional[str] = None, max_tokens: int = 600):
        import openai

        self.model = model or os.environ.get("WORDFINDER_MODEL")
        if not self.model:
            raise ValueError("Set WORDFINDER_MODEL (the team has not fixed a model yet)")
        self.max_tokens = max_tokens
        self.last_error: Optional[str] = None  # most recent API failure, shown in the UI
        self._client = openai.OpenAI(max_retries=8)  # retry rate limits (e.g. Groq free tier) with backoff

    def complete(self, system, user, examples=()):
        messages = [{"role": "system", "content": system}]
        for ex_user, ex_assistant in examples:
            messages += [{"role": "user", "content": ex_user},
                         {"role": "assistant", "content": ex_assistant}]
        messages.append({"role": "user", "content": user})
        try:
            resp = self._client.chat.completions.create(
                model=self.model, max_tokens=self.max_tokens, messages=messages,
                temperature=0,  # same input -> same answer, so runs and variants are comparable
            )
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"[:300]
            raise
        return resp.choices[0].message.content


def parse_json(text: str):
    """Extract the first JSON object or array from model output, or None."""
    text = re.sub(r"```(?:json)?", "", text)
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                value, _ = json.JSONDecoder().raw_decode(text[i:])
                return value
            except json.JSONDecodeError:
                continue
    return None


def parse_first_letters(description: str) -> Optional[str]:
    m = LETTER_RE.search(description)
    if not m:
        return None
    a, b = m.group(1).lower(), (m.group(2) or "").lower()
    if not b:
        return a
    lo, hi = sorted((a, b))
    return "".join(chr(c) for c in range(ord(lo), ord(hi) + 1))


def heuristic_constraints(description: str, sentence: Optional[str]) -> Constraints:
    """Rule-based fallback: read the words around the blank."""
    c = Constraints(first_letters=parse_first_letters(description))
    if not sentence:
        return c
    m = BLANK_RE.search(sentence)
    if not m:
        return c
    left = re.findall(r"[a-zA-Z']+", sentence[: m.start()].lower())
    right = re.findall(r"[a-zA-Z']+|[.,;!?]", sentence[m.end():].lower())
    prev = left[-1] if left else ""
    nxt = right[0] if right else ""
    if prev == "to":
        c.pos, c.form = "v", "base"
    elif prev in DETERMINERS:
        c.pos = "n" if (not nxt or nxt in ".,;!?" or nxt in {"of", "and", "to", "in", "on"}) else None
    elif prev in INTENSIFIERS:
        c.pos = "a"
    elif prev in LINKING_VERBS:
        c.pos = "a"
    elif prev in BE_FORMS:
        c.pos = None  # adjective or noun complement: too ambiguous to constrain
    if prev in {"many", "several", "few", "these", "those", "two", "three"}:
        c.pos, c.form = "n", "plural"
    return c


def extract_constraints(llm: Optional[LLM], description: str, sentence: Optional[str],
                        examples=()) -> Constraints:
    base = heuristic_constraints(description, sentence)
    if llm is None:
        return base
    try:
        raw = llm.complete(
            prompts.CONSTRAINT_SYSTEM,
            prompts.CONSTRAINT_USER.format(description=description, sentence=sentence or "(none)"),
            examples,
        )
        data = parse_json(raw)
    except Exception:
        return base
    if not isinstance(data, dict):
        return base
    pos = data.get("pos")
    form = data.get("form")
    letters = data.get("first_letter")
    return Constraints(
        pos=pos if pos in ("n", "v", "a", "r") else base.pos,
        form=form if form in ("base", "plural", "past", "gerund", "third_person") else base.form,
        # an explicit hint typed by the user always wins over the model's reading
        first_letters=base.first_letters or (letters.lower() if isinstance(letters, str) and letters else None),
        category=data.get("category") if isinstance(data.get("category"), str) else None,
    )


def propose_candidates(llm: Optional[LLM], description: str, sentence: Optional[str],
                       constraints: Constraints, n: int = 10, examples=()) -> list:
    """Return [(word, confidence)] proposed by the LLM; [] if no LLM or on failure."""
    if llm is None:
        return []
    try:
        raw = llm.complete(
            prompts.PROPOSE_SYSTEM.format(n=n),
            prompts.PROPOSE_USER.format(
                description=description, sentence=sentence or "(none)",
                constraints=json.dumps(constraints.__dict__)),
            examples,
        )
        data = parse_json(raw)
    except Exception:
        return []
    if not isinstance(data, list):
        return []
    out = []
    for i, item in enumerate(data):
        if isinstance(item, str):
            word, conf = item, None
        elif isinstance(item, dict) and isinstance(item.get("word"), str):
            word, conf = item["word"], item.get("confidence")
        else:
            continue
        word = word.strip().lower()
        if not word or " " in word:
            continue
        if not isinstance(conf, (int, float)):
            conf = max(0.1, 1.0 - 0.05 * i)  # fall back to list order
        out.append((word, float(min(1.0, max(0.0, conf)))))
    return out
