# Word Finder

A neurosymbolic tip-of-the-tongue assistant for CMSC 412/612. The user describes a word
and optionally pastes the sentence it belongs in. An LLM, Datamuse and an embedding search
over WordNet definitions propose candidates; a WordNet rule engine filters and ranks them.

## Pipeline

1. **Constraint extraction** (`llm.py`): part of speech and word form from the sentence slot, first-letter hint from the description. Falls back to rule-based heuristics without an LLM.
2. **Candidate generation** (`llm.py`, `datamuse.py`, `embeddings.py`): LLM proposals, Datamuse `ml=` query, nearest WordNet definitions (TF-IDF by default, swappable for dense embeddings).
3. **WordNet rule engine** (`rules.py`): rejects non-words, wrong first letter and wrong part of speech; picks the sense closest to the description and scores its WordNet facts against the description.
Every LLM call is few-shot: `fewshot.py` sends the 3 most similar examples from the knowledge store
`wordfinder/prompt_examples.jsonl` as earlier conversation turns. Never use evaluation target words in it.

4. **Rerank, explain, clarify** (`ranking.py`, `explain.py`): weighted sum of source score, embedding similarity and rule score. Explanations may only cite synonyms/hypernyms that exist in WordNet (LLM claims are verified, otherwise a template built from WordNet is used). If the top two are nearly tied, one clarifying question is generated.

## Setup

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('wordnet')"   # also downloaded automatically on first run
```

```bash
export OPENAI_API_KEY=...
export WORDFINDER_MODEL=gpt-4o-mini
# optional dense embeddings (pip install sentence-transformers):
export WORDFINDER_EMBEDDER=all-MiniLM-L6-v2
```

## Run

```bash
python -m wordfinder "the fear of heights, starts with a-c" --sentence "She never looked down from the balcony because of her ___."
python app.py            # web UI on http://localhost:5000 (warms WordNet and the index before serving)
python -m unittest discover -s tests
```

## Evaluation

`python eval/run_eval.py data/sample_testset.jsonl` compares four variants (LLM only, LLM + Datamuse,
LLM + WordNet, full) on top-1/3/10 accuracy. `data/sample_testset.jsonl` has 55 hand-written items. A unit test checks that none of the target words appear in the few-shot store (`prompt_examples.jsonl`).

`eval/build_testset.py` auto-generates more items from WordNet glosses,
but each description is just the target word's own dictionary definition — **circular** for a system that
searches WordNet definitions. `run_eval.py` excludes these (`source="wordnet_gloss"`) by default.
## Status and known limits

- Unit tests (`tests/`) run on a small hand-written lexicon with a fake LLM and a fake Datamuse session. They check the pipeline logic.
- Has been run end to end against real WordNet via NLTK, the live Datamuse API, and a real LLM (`gpt-4o-mini`). The ranking weights in `ranking.py` and the clarifying-question tie margin are still hand-set, not tuned on held-out data.
- The first-load race (concurrent first requests to NLTK's lazy WordNet loader) is fixed: loads are locked, `app.py` builds the finder and index once before serving, and tests cover concurrent first requests.
- Embeddings are TF-IDF over definitions by default, which is weak for loose descriptions. Set `WORDFINDER_EMBEDDER` to a sentence-transformers model name to use dense embeddings; run the eval both ways and report both.
- Morphology is rule-based: irregular forms beyond a short list and consonant doubling ("jogged") are not handled.
- WordNet has little slang and few recent words.
- Not implemented yet: constrained decoding (stretch goal).

## Ranking and display notes

- **Verify-then-backfill ranking.** Diagnosis of the first full eval (`eval/diagnose.py`) showed Datamuse and retrieval words beating the LLM's correct answer, because the rule and embedding scores measure word overlap with the description, which is what retrieval selects on. Now the LLM proposes, the WordNet rules verify, and retrieval/Datamuse backfill: accepted LLM words keep the LLM's own order (the rule score is only a tiebreak), and words only Datamuse/retrieval found come after them. So the full pipeline differs from the LLM alone only where a rule rejects a word. If the LLM returns nothing, ranking falls back to balanced weights (`NO_LLM_WEIGHTS`).
- **Adjective/adverb slots.** A slot read as adjective also accepts adverbs (and vice versa) at a lower rule score: "wrapped it very ___" takes an adverb, but the heuristic reads "very ___" as an adjective slot.
- **Fair evaluation.** The LLM runs at temperature 0, and every eval script caches LLM and Datamuse answers (`wordfinder/caching.py`), so all variants rank the same candidates. Before, each variant made its own LLM calls and got different answers.

- Datamuse scores are normalised so its best hit is always 1.0, even for a poor match. A candidate proposed only by Datamuse now gets half that source score; it keeps the full score when the LLM or retrieval also proposed it (`Candidate.source_score`).
- Results scoring below 60% of the top result get no LLM explanation (`EXPLAIN_FRACTION` in `pipeline.py`) and are hidden in the web UI (`DISPLAY_FRACTION` in `app.py`). The ranking used by the eval is unchanged.
- If an LLM call fails (no credits, bad key, rate limit) the UI shows a red warning with the error instead of silently falling back to Datamuse and WordNet.
- `Weights.datamuse_alone` sets that discount (0.5 in the no-LLM fallback weights; irrelevant when the LLM answers, since Datamuse-only words then rank after all LLM words). `eval/sweep_weights.py` searches the weights, but tuned weights did worse on held-out items, so the defaults are kept. The eval and sweep skip LLM explanations (`explain_results=False`) and the sweep caches LLM/Datamuse answers, so a full sweep costs about one pass of API calls.
- The 60% display/explanation thresholds are hand-set.

## Constraint test

`python eval/run_constraint_eval.py data/sample_testset.jsonl` adds a letter constraint to each description and compares the LLM alone with the full pipeline. Settings: `exact` (the target's first letter), `range` (a three-letter range containing it), and `stress` (a letter the target does not start with, so the model has to stretch; no gold answer). It reports accuracy where measurable, and how often the top 5 break the letter, contain a non-word, or have the wrong part of speech for the sentence slot. Plain accuracy does not show what the symbolic layer adds; this does.

## Diagnosing misses

`python eval/diagnose.py data/sample_testset.jsonl` runs the full pipeline once and, for every item it gets wrong, says whether the target was never proposed, rejected by a rule (with the reason), or outranked (with both candidates' score components). `eval/sweep_weights.py` also reports the LLM-only baseline on the same held-out half.

## Web UI

Beside the ranked suggestions, the UI shows a "What the WordNet rules did" panel: the constraints enforced, the LLM's raw proposals (green = survived, struck-out = rejected) and the rule that rejected each candidate. The same data is in the `/api/find` response (`constraints`, `llm_raw`, `rejected`).

## Results

55 hand-written items, gpt-4o-mini at temperature 0. All variants rank the same cached LLM answers.

**Accuracy** (`eval/run_eval.py`):

| Variant | top-1 | top-3 | top-10 |
|---|---|---|---|
| llm_only | 0.73 | 0.93 | 0.95 |
| llm_datamuse | 0.73 | 0.93 | 0.95 |
| llm_wordnet | 0.73 | 0.93 | 0.95 |
| full | 0.73 | 0.93 | 0.95 |

**Hard constraints** (`eval/run_constraint_eval.py`). A letter constraint is added to each description: `exact` = the target's first letter, `range` = a three-letter range containing it, `stress` = a letter the target does not start with (no gold answer; the model has to stretch). Rates over 55 items; "top 5" means any of the top five answers.

| Setting | Variant | acc@1 | acc@3 | top answer breaks letter | top 5 breaks letter | non-word in top 5 | wrong POS in top 5 | empty |
|---|---|---|---|---|---|---|---|---|
| exact | llm_only | 0.87 | 0.95 | 0.00 | 0.02 | 0.07 | 0.11 | 0.00 |
| exact | full | 0.87 | 0.95 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| range | llm_only | 0.78 | 0.93 | 0.02 | 0.44 | 0.02 | 0.04 | 0.00 |
| range | full | 0.78 | 0.93 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| stress | llm_only | – | – | 0.35 | 0.44 | 0.11 | 0.11 | 0.00 |
| stress | full | – | – | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

**What the numbers say.** The symbolic layer costs no accuracy: the full pipeline matches the LLM alone in every setting. What it adds is a guarantee. Under pressure the LLM alone breaks the letter constraint in its top answer 35% of the time and somewhere in its top five 44% of the time, and puts a non-word or a wrong part of speech in its top five on up to 11% of items. The full pipeline does none of these, in any setting, and never returned an empty answer. With 55 items, one item is about 2 points.

**How we got here.** Earlier versions blended LLM, Datamuse, retrieval, rule and embedding scores in one weighted sum, and the full pipeline did much worse than the LLM alone:

| Run | llm_only top-1 | full top-1 |
|---|---|---|
| 1: balanced weights; Datamuse's top hit always scored 1.0 | 0.73 | 0.25 |
| 2: Datamuse-only words discounted | 0.71 | 0.40 |
| 3: LLM-first weights (held-out half, 27 items) | 0.70 | 0.63 |
| 4: verify-then-backfill, shared cached LLM answers | 0.73 | 0.73 |

`eval/diagnose.py` showed the cause: Datamuse and retrieval words scored high on the rule and embedding terms, which measure word overlap with the description, the same thing retrieval selects on, and so pushed out the LLM's correct answer in 31 of 55 items. Weights tuned on one half of the items did worse on the other half (0.56 top-1), so tuning was not the fix. Letting the LLM propose and the rules only veto was. Runs 1 and 2 also let each variant make its own non-deterministic LLM calls; runs from 4 on share one cached set.

## Next steps

- Record the `range` and `stress` constraint results under Results.: `python eval/sweep_weights.py data/sample_testset.jsonl` picks weights on half the items and reports them on the other half.
- Test variations of the prompts in `prompts.py` and the worked examples in `wordfinder/prompt_examples.jsonl` to see what actually improves `gpt-4o-mini`'s output.
