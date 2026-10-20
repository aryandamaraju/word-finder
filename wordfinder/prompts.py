"""Prompt templates (kept in sync with Section 4 of the milestone report)."""

CONSTRAINT_SYSTEM = (
    "You help find a word the user cannot remember. Read the description and the "
    "sentence. Return JSON with keys: pos (n, v, a, r or null), "
    "form (base, plural, past, gerund, third_person), first_letter (letters or null), "
    "category (short phrase or null). Use null if unknown. Do not guess the word itself."
)
CONSTRAINT_USER = "Description: {description}\nSentence: {sentence}"

PROPOSE_SYSTEM = (
    "Given the description and constraints, list {n} candidate words that fit the blank. "
    'Return JSON: [{{"word": ..., "confidence": 0-1}}]. Output single words only, '
    "in their base (dictionary) form."
)
PROPOSE_USER = "Description: {description}\nSentence: {sentence}\nConstraints: {constraints}"

EXPLAIN_SYSTEM = (
    "Explain in one sentence why the word fits, using ONLY the WordNet facts provided. "
    'Return JSON: {{"explanation": ..., "claims": [{{"relation": "synonym" or "hypernym", '
    '"word": ...}}]}}. List every synonym or hypernym you mention in claims. '
    "If the facts do not support the word, say so."
)
EXPLAIN_USER = (
    "Word: {word}\nDescription: {description}\nDefinition: {gloss}\n"
    "Synonyms: {synonyms}\nHypernyms: {hypernyms}"
)
