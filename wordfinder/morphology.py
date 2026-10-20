"""Tiny morphology helpers (lemma guesses and inflection).

Deliberately simple and rule-based. Irregular forms are covered only for a
handful of very common words; this is a known limitation.
"""
from __future__ import annotations

IRREGULAR_PAST = {
    "run": "ran", "go": "went", "see": "saw", "take": "took", "make": "made",
    "give": "gave", "find": "found", "think": "thought", "buy": "bought",
    "bring": "brought", "come": "came", "know": "knew", "get": "got",
    "say": "said", "tell": "told", "leave": "left", "feel": "felt",
}
IRREGULAR_PLURAL = {
    "child": "children", "person": "people", "man": "men", "woman": "women",
    "mouse": "mice", "foot": "feet", "tooth": "teeth",
}
VOWELS = "aeiou"


def lemma_guesses(word: str) -> list:
    """Possible base forms of a surface word, most specific first."""
    w = word.lower().strip()
    out = [w]
    if w.endswith("ies") and len(w) > 4:
        out.append(w[:-3] + "y")
    if w.endswith("es") and len(w) > 3:
        out.append(w[:-2])
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        out.append(w[:-1])
    if w.endswith("ied") and len(w) > 4:
        out.append(w[:-3] + "y")
    if w.endswith("ed") and len(w) > 4:
        out += [w[:-2], w[:-1]]
    if w.endswith("ing") and len(w) > 5:
        out += [w[:-3], w[:-3] + "e"]
    seen, uniq = set(), []
    for g in out:
        if g not in seen:
            seen.add(g)
            uniq.append(g)
    return uniq


def _consonant_y(w: str) -> bool:
    return len(w) > 1 and w.endswith("y") and w[-2] not in VOWELS


def inflect(lemma: str, pos: str, form: str) -> str:
    """Return the surface form of ``lemma`` for the requested form."""
    w = lemma.lower()
    if form == "base" or not form:
        return lemma
    if form in ("plural", "third_person"):
        if form == "plural" and pos != "n":
            return lemma
        if form == "third_person" and pos != "v":
            return lemma
        if form == "plural" and w in IRREGULAR_PLURAL:
            return IRREGULAR_PLURAL[w]
        if _consonant_y(w):
            return w[:-1] + "ies"
        if w.endswith(("s", "x", "z", "ch", "sh")):
            return w + "es"
        return w + "s"
    if pos != "v":
        return lemma
    if form == "past":
        if w in IRREGULAR_PAST:
            return IRREGULAR_PAST[w]
        if w.endswith("e"):
            return w + "d"
        if _consonant_y(w):
            return w[:-1] + "ied"
        return w + "ed"
    if form == "gerund":
        if w.endswith("ie"):
            return w[:-2] + "ying"
        if w.endswith("e") and not w.endswith("ee"):
            return w[:-1] + "ing"
        return w + "ing"
    return lemma
