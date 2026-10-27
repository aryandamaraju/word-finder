"""Grounded explanations: only relations that exist in the lexicon may be claimed."""
from __future__ import annotations

from typing import Optional

from . import prompts
from .llm import LLM, parse_json
from .types import POS_NAMES, Sense


def template_explanation(sense: Sense) -> str:
    """Always-grounded explanation built directly from lexicon facts."""
    text = f"{sense.lemma} ({POS_NAMES.get(sense.pos, sense.pos)}): {sense.gloss}"
    if sense.hypernyms:
        text += f"; a kind of {', '.join(sense.hypernyms[:2])}"
    if sense.synonyms:
        text += f"; also: {', '.join(sense.synonyms[:3])}"
    return text + "."


def verify_claims(claims, sense: Sense) -> bool:
    """True only if every claimed synonym/hypernym really is one in the lexicon."""
    if not isinstance(claims, list):
        return False
    facts = {
        "synonym": {w.lower() for w in sense.synonyms},
        "hypernym": {w.lower() for w in sense.hypernyms},
    }
    for claim in claims:
        if not isinstance(claim, dict):
            return False
        relation, word = claim.get("relation"), claim.get("word")
        if relation not in facts or not isinstance(word, str) or word.lower() not in facts[relation]:
            return False
    return True


def llm_explanation(llm: Optional[LLM], description: str, sense: Sense,
                    examples=()) -> Optional[str]:
    """An LLM-written explanation, or None if it is missing or makes an unsupported claim."""
    if llm is None:
        return None
    try:
        raw = llm.complete(
            prompts.EXPLAIN_SYSTEM,
            prompts.EXPLAIN_USER.format(
                word=sense.lemma, description=description, gloss=sense.gloss,
                synonyms=", ".join(sense.synonyms) or "(none)",
                hypernyms=", ".join(sense.hypernyms) or "(none)"),
            examples,
        )
        data = parse_json(raw)
    except Exception:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("explanation"), str):
        return None
    return data["explanation"] if verify_claims(data.get("claims", []), sense) else None


def explain(llm: Optional[LLM], description: str, sense: Sense, examples=()) -> str:
    return llm_explanation(llm, description, sense, examples) or template_explanation(sense)
