"""Compare the four system variants on a JSONL test set:
top-1/3/10 accuracy, plus an embedding-based similarity score.

Usage: python eval/run_eval.py data/sample_testset.jsonl [--include-gloss]

Each line: {"description": ..., "sentence": ... or null, "target": ..., "source": "human"|"wordnet_gloss"}
The LLM-based variants need OPENAI_API_KEY and WORDFINDER_MODEL; without
them the "LLM" source is empty and the numbers only reflect Datamuse/WordNet.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wordfinder.embeddings import cosine_to_query
from wordfinder.caching import add_caches  # noqa: E402
from wordfinder.factory import build_finder  # noqa: E402
from wordfinder.pipeline import VARIANTS  # noqa: E402

KS = (1, 3, 10)


def embedding_similarity(lexicon, embedder, word_a: str, word_b: str) -> float:
    """ As discussed in class on 11/19, embedding-based metrics are the evaluation that will benefit us. 
    This will assess the cosine similarity between two words found in wordnet.
    """
    senses_a, senses_b = lexicon.lookup(word_a), lexicon.lookup(word_b)
    if not senses_a or not senses_b:
        return 0.0
    m = embedder.encode([senses_a[0].text()])
    q = embedder.encode([senses_b[0].text()])
    return float(cosine_to_query(m, q)[0])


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

    finder = add_caches(build_finder())  # every variant sees the same LLM/Datamuse answers
    print("loading WordNet and building the index...", flush=True)
    finder.index
    if finder.llm is None:
        print("WARNING: no LLM configured; LLM-based variants have no LLM candidates")
    print(f"{len(items)} items")
    for name, flags in VARIANTS.items():
        hits = {k: 0 for k in KS}
        similarity_score = []
        for n, it in enumerate(items, 1):
            print(f"\r{name}: {n}/{len(items)}", end="", flush=True)
            res = finder.find(it["description"], it.get("sentence"), explain_results=False, **flags)
            words = [(c.sense.lemma if c.sense else c.word) for c in res.ranked]
            for k in KS:
                hits[k] += it["target"].lower() in words[:k]
            # a variant can return nothing (e.g. llm_only with no LLM); that counts as a miss
            similarity_score.append(embedding_similarity(finder.lexicon, finder.embedder, words[0], it["target"])
                                    if words else 0.0)
        print("\r" + " " * 40 + "\r", end="")
        row = "  ".join(f"top-{k} {hits[k] / len(items):.2f}" for k in KS)
        print(f"{name:14s} {row}  top1-embed-sim {sum(similarity_score) / len(similarity_score):.2f}")


if __name__ == "__main__":
    main()
