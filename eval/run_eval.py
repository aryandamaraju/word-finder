"""Compare the four system variants on a JSONL test set (top-1/3/10 accuracy).

Usage: python eval/run_eval.py data/sample_testset.jsonl [--include-gloss]

Each line: {"description": ..., "sentence": ... or null, "target": ..., "source": "human"|"wordnet_gloss"}
The LLM-based variants need ANTHROPIC_API_KEY and WORDFINDER_MODEL; without
them the "LLM" source is empty and the numbers only reflect Datamuse/WordNet.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wordfinder.factory import build_finder  # noqa: E402
from wordfinder.pipeline import VARIANTS  # noqa: E402

KS = (1, 3, 10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("testset")
    ap.add_argument("--include-gloss", action="store_true",
                    help="also use wordnet_gloss items (circular for retrieval; see build_testset.py)")
    args = ap.parse_args()

    items = [json.loads(line) for line in open(args.testset) if line.strip()]
    if not args.include_gloss:
        skipped = sum(1 for i in items if i.get("source") == "wordnet_gloss")
        items = [i for i in items if i.get("source") != "wordnet_gloss"]
        if skipped:
            print(f"skipped {skipped} wordnet_gloss items (circular); use --include-gloss to keep")
    if not items:
        sys.exit("no items to evaluate")

    finder = build_finder()
    if finder.llm is None:
        print("WARNING: no LLM configured; LLM-based variants have no LLM candidates")
    print(f"{len(items)} items")
    for name, flags in VARIANTS.items():
        hits = {k: 0 for k in KS}
        for it in items:
            res = finder.find(it["description"], it.get("sentence"), **flags)
            words = [(c.sense.lemma if c.sense else c.word) for c in res.ranked]
            for k in KS:
                hits[k] += it["target"].lower() in words[:k]
        row = "  ".join(f"top-{k} {hits[k] / len(items):.2f}" for k in KS)
        print(f"{name:14s} {row}")


if __name__ == "__main__":
    main()
