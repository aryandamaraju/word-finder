"""Grid search over the ranking weights (source / embed / rule) and the Datamuse discount.

Usage: python eval/sweep_weights.py data/sample_testset.jsonl [--include-gloss]

LLM and Datamuse answers are cached, so each item costs the LLM calls of ONE pass; every
weight setting after that re-ranks the cached candidates for free. Explanations are skipped.
Items are split into a tuning half (even lines) and a held-out half (odd lines). The best
setting is chosen on the tuning half only and then reported on the held-out half, so the
number you quote is not the one the weights were fitted to.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wordfinder.caching import add_caches  # noqa: E402
from wordfinder.factory import build_finder  # noqa: E402
from wordfinder.ranking import Weights  # noqa: E402

GRID = [0.0, 0.3, 0.6]   # source / embed / rule, each normalised to sum to 1
DATAMUSE_ALONE = [0.0, 0.5, 1.0]
LLM_BONUS = [0.0, 1.0]


def score(finder, items, w):
    finder.weights = w
    top1 = top3 = mrr = 0.0
    for it in items:
        res = finder.find(it["description"], it.get("sentence"), explain_results=False)
        words = [(c.sense.lemma if c.sense else c.word) for c in res.ranked]
        t = it["target"].lower()
        top1 += bool(words) and words[0] == t
        top3 += t in words[:3]
        mrr += 1 / (words.index(t) + 1) if t in words else 0.0
    n = len(items)
    return top1 / n, top3 / n, mrr / n


def score_variant(finder, items, flags):
    top1 = top3 = mrr = 0.0
    for it in items:
        res = finder.find(it["description"], it.get("sentence"), explain_results=False, **flags)
        words = [(c.sense.lemma if c.sense else c.word) for c in res.ranked]
        t = it["target"].lower()
        top1 += bool(words) and words[0] == t
        top3 += t in words[:3]
        mrr += 1 / (words.index(t) + 1) if t in words else 0.0
    n = len(items)
    return top1 / n, top3 / n, mrr / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("testset")
    ap.add_argument("--include-gloss", action="store_true")
    args = ap.parse_args()
    items = [json.loads(l) for l in open(args.testset) if l.strip()]
    if not args.include_gloss:
        items = [i for i in items if i.get("source") != "wordnet_gloss"]
    tune, held = items[0::2], items[1::2]
    finder = add_caches(build_finder())
    print("loading WordNet and building the index...", flush=True)
    finder.index
    triples = sorted({tuple(round(x / sum(t), 2) for x in t)
                      for t in itertools.product(GRID, repeat=3) if sum(t) > 0})
    settings = [Weights(*t, datamuse_alone=d, llm_bonus=b)
                for t in triples for d in DATAMUSE_ALONE for b in LLM_BONUS]
    print(f"{len(tune)} tuning items, {len(held)} held-out items, {len(settings)} settings")
    print("first pass (makes the API calls)...", flush=True)
    score(finder, tune, Weights())  # warm the cache (the only pass that makes API calls)
    score(finder, held, Weights())
    best = None
    for i, w in enumerate(settings, 1):
        print(f"\rsetting {i}/{len(settings)}", end="", flush=True)
        top1, top3, mrr = score(finder, tune, w)
        if best is None or (mrr, top1) > best[0]:
            best = ((mrr, top1), w)
    print()
    w = best[1]
    base = score_variant(finder, held, dict(use_datamuse=False, use_retrieval=False, use_rules=False))
    d = score(finder, held, Weights())
    b = score(finder, held, w)
    print(f"\nbest on tuning half: source={w.source} embed={w.embed} rule={w.rule} datamuse_alone={w.datamuse_alone} llm_bonus={w.llm_bonus}")
    print(f"held-out  llm_only baseline: top-1 {base[0]:.2f}  top-3 {base[1]:.2f}  MRR {base[2]:.2f}")
    print(f"held-out  default: top-1 {d[0]:.2f}  top-3 {d[1]:.2f}  MRR {d[2]:.2f}")
    print(f"held-out  tuned:   top-1 {b[0]:.2f}  top-3 {b[1]:.2f}  MRR {b[2]:.2f}")


if __name__ == "__main__":
    main()
