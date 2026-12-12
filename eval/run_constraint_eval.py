"""Does the system respect hard constraints? LLM alone vs the full pipeline, under pressure.

Usage: python eval/run_constraint_eval.py data/sample_testset.jsonl [--settings exact range stress]

A constraint is appended to each description. Settings:
  exact  - ", starts with <target's first letter>"            (accuracy is measurable)
  range  - ", starts with a letter from X to Y" (3-letter range containing the target's letter)
  stress - ", starts with <a letter the target does NOT start with>" (no gold answer: the model
           has to stretch, which is where it breaks rules or invents words)

Reported per variant (rates over items):
  acc@1, acc@3      - target ranked 1st / in top 3 (exact and range only)
  letter@1, letter@5 - top answer / any of top 5 breaks the letter constraint
  nonword@5         - any of top 5 is not a dictionary word (not in WordNet)
  pos@5             - any of top 5 has no sense with the part of speech the sentence slot needs
  empty             - nothing returned at all (the honest answer when nothing fits)
All variants rank the same cached LLM answers, so differences come from the rules alone.
"""
import argparse
import json
import random
import re
import string
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wordfinder.caching import add_caches  # noqa: E402
from wordfinder.factory import build_finder  # noqa: E402
from wordfinder.llm import LETTER_RE  # noqa: E402
from wordfinder.pipeline import VARIANTS  # noqa: E402

SHOW = ("llm_only", "full")
# letters that start plenty of English words, so the stress constraint is hard but not absurd
STRESS_LETTERS = "abcdefghilmnoprstuw"
COMPATIBLE = {"a": {"a", "r"}, "r": {"r", "a"}, "n": {"n"}, "v": {"v"}}


def constraint_for(setting, target, rng):
    t = target[0].lower()
    if setting == "exact":
        return f"starts with {t}", t
    if setting == "range":
        i = string.ascii_lowercase.index(t)
        lo = max(0, min(i - rng.randint(0, 2), 23))
        letters = string.ascii_lowercase[lo:lo + 3]
        return f"starts with a letter from {letters[0]} to {letters[-1]}", letters
    letter = rng.choice([c for c in STRESS_LETTERS if c != t])
    return f"starts with {letter}", letter


def strip_letter_hint(description):
    """Some descriptions already contain a hint ("..., starts with p"); remove it so the
    added constraint is the only one (otherwise the two can conflict)."""
    return re.sub(r"\s*,?\s*" + LETTER_RE.pattern, "", description, flags=re.IGNORECASE).strip()


def is_word(lexicon, w):
    return bool(lexicon.lookup(w))


def pos_ok(lexicon, w, pos):
    if not pos:
        return True
    senses = lexicon.lookup(w)
    return not senses or any(s.pos in COMPATIBLE.get(pos, {pos}) for s in senses)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("testset")
    ap.add_argument("--settings", nargs="+", default=["exact", "range", "stress"],
                    choices=["exact", "range", "stress"])
    ap.add_argument("--include-gloss", action="store_true")
    args = ap.parse_args()
    items = [json.loads(l) for l in open(args.testset) if l.strip()]
    if not args.include_gloss:
        items = [i for i in items if i.get("source") != "wordnet_gloss"]
    finder = add_caches(build_finder())
    print("loading WordNet and building the index...", flush=True)
    finder.index
    if finder.llm is None:
        print("WARNING: no LLM configured; llm_only will return nothing")
    lex = finder.lexicon
    print(f"{len(items)} items per setting")
    for setting in args.settings:
        print(f"\n[{setting}]")
        for name in SHOW:
            rng = random.Random(0)  # same constraints for both variants
            m = dict(acc1=0, acc3=0, letter1=0, letter5=0, nonword5=0, pos5=0, empty=0)
            for n, it in enumerate(items, 1):
                print(f"\r  {name}: {n}/{len(items)}", end="", flush=True)
                hint, letters = constraint_for(setting, it["target"], rng)
                res = finder.find(f"{strip_letter_hint(it['description'])}, {hint}", it.get("sentence"),
                                  explain_results=False, **VARIANTS[name])
                words = [(c.sense.lemma if c.sense else c.word).lower() for c in res.ranked[:5]]
                t = it["target"].lower()
                pos = res.constraints.pos
                m["acc1"] += bool(words) and words[0] == t
                m["acc3"] += t in words[:3]
                m["letter1"] += bool(words) and words[0][0] not in letters
                m["letter5"] += any(w[0] not in letters for w in words)
                m["nonword5"] += any(not is_word(lex, w) for w in words)
                m["pos5"] += any(not pos_ok(lex, w, pos) for w in words)
                m["empty"] += not words
            k = len(items)
            acc = (f"acc@1 {m['acc1'] / k:.2f}  acc@3 {m['acc3'] / k:.2f}  "
                   if setting != "stress" else "")
            print(f"\r  {name:9s} {acc}letter@1 {m['letter1'] / k:.2f}  letter@5 {m['letter5'] / k:.2f}  "
                  f"nonword@5 {m['nonword5'] / k:.2f}  pos@5 {m['pos5'] / k:.2f}  empty {m['empty'] / k:.2f}")


if __name__ == "__main__":
    main()
