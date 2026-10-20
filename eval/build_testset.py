"""Build WordNet-gloss test items (automatic source). Requires NLTK + WordNet.

Usage: python eval/build_testset.py --n 200 --out data/gloss_testset.jsonl

IMPORTANT: gloss-derived items are circular for any system that retrieves
over WordNet definitions, because the description IS the target's own
definition. They are tagged source="wordnet_gloss" and run_eval.py skips them
by default. Paraphrase them (by hand or with an LLM, and disclose it) or rely
on human-written items for the headline numbers.
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wordfinder.lexicon import WordNetLexicon  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/gloss_testset.jsonl")
    args = ap.parse_args()

    lex = WordNetLexicon()
    items = []
    for s in lex.all_senses():
        words = s.gloss.lower().split()
        if len(words) < 5 or s.lemma in words or "-" in s.lemma or not s.lemma.isalpha():
            continue
        items.append({"description": s.gloss, "sentence": None, "target": s.lemma,
                      "pos": s.pos, "source": "wordnet_gloss"})
    random.Random(args.seed).shuffle(items)
    seen, out = set(), []
    for it in items:
        if it["target"] not in seen:
            seen.add(it["target"])
            out.append(it)
        if len(out) >= args.n:
            break
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for it in out:
            f.write(json.dumps(it) + "\n")
    print(f"wrote {len(out)} items to {args.out}")


if __name__ == "__main__":
    main()
