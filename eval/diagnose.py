"""Explain WHY the full pipeline misses each item: never proposed, rejected by a rule, or outranked.

Usage: python eval/diagnose.py data/sample_testset.jsonl

One pass of the full pipeline (no explanations) plus the LLM-only baseline on each item.
Prints a summary and one line per failure. Paste the output back for analysis.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wordfinder.caching import add_caches  # noqa: E402
from wordfinder.factory import build_finder  # noqa: E402


def lemma(c):
    return c.sense.lemma if c.sense else c.word


def parts(c):
    return (f"llm={c.llm_conf:.2f} dm={c.datamuse:.2f} ret={c.retrieved:.2f} "
            f"emb={c.embed_sim:.2f} rule={c.rule_score:.2f} score={c.score:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("testset")
    ap.add_argument("--include-gloss", action="store_true")
    args = ap.parse_args()
    items = [json.loads(l) for l in open(args.testset) if l.strip()]
    if not args.include_gloss:
        items = [i for i in items if i.get("source") != "wordnet_gloss"]
    finder = add_caches(build_finder())
    finder.index
    counts = {"ok": 0, "never_proposed": 0, "rejected": 0, "outranked": 0}
    lines = []
    llm_ok = full_ok = lost = 0
    for it in items:
        t = it["target"].lower()
        base = finder.find(it["description"], it.get("sentence"), explain_results=False,
                           use_datamuse=False, use_retrieval=False, use_rules=False)
        base_top = lemma(base.ranked[0]) if base.ranked else None
        res = finder.find(it["description"], it.get("sentence"), explain_results=False)
        ranked = res.ranked
        rejected = {c.word.lower(): c for c in res.rejected}
        rejected.update({lemma(c): c for c in res.rejected})
        hit = next((i for i, c in enumerate(ranked) if lemma(c) == t), None)
        llm_ok += base_top == t
        full_ok += hit == 0
        lost += (base_top == t) and hit != 0
        if hit == 0:
            counts["ok"] += 1
            continue
        tag = f"{t!r} | llm_only top1={base_top!r} | full top1={lemma(ranked[0]) if ranked else None!r}"
        if hit is not None:
            counts["outranked"] += 1
            lines.append(f"OUTRANKED  {tag}\n    target #{hit + 1}: {parts(ranked[hit])}\n"
                         f"    winner    : {parts(ranked[0])}  sources={sorted(ranked[0].sources)}")
        elif t in rejected:
            counts["rejected"] += 1
            c = rejected[t]
            lines.append(f"REJECTED   {tag}\n    reason: {c.rejected_because}  sources={sorted(c.sources)}\n"
                         f"    constraints: pos={res.constraints.pos} form={res.constraints.form} "
                         f"first={res.constraints.first_letters}")
        else:
            counts["never_proposed"] += 1
            lines.append(f"NOT IN POOL (or below top 10)  {tag}")
    print(f"\n{len(items)} items. full top-1 correct: {full_ok}, llm_only top-1 correct: {llm_ok}, "
          f"correct for llm_only but lost by full: {lost}")
    print("full pipeline outcome:", counts)
    print("\n".join(["", *lines]))


if __name__ == "__main__":
    main()
