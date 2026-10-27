# Word Finder

A neurosymbolic tip-of-the-tongue assistant for CMSC 412/612. The user describes a word
and optionally pastes the sentence it belongs in. An LLM, Datamuse and an embedding search
over WordNet definitions propose candidates; a WordNet rule engine filters and ranks them.

## Pipeline

1. **Constraint extraction** (`llm.py`): part of speech and word form from the sentence slot, first-letter hint from the description. Falls back to rule-based heuristics without an LLM.
2. **Candidate generation** (`llm.py`, `datamuse.py`, `embeddings.py`): LLM proposals, Datamuse `ml=` query, nearest WordNet definitions (TF-IDF by default, swappable for dense embeddings).
3. **WordNet rule engine** (`rules.py`): rejects non-words, wrong first letter and wrong part of speech; picks the sense closest to the description and scores its WordNet facts against the description.
Every LLM call is few-shot: `fewshot.py` sends the 3 most similar examples from the knowledge store
`wordfinder/prompt_examples.jsonl` as earlier conversation turns. Never use evaluation target words in it (a test checks).

4. **Rerank, explain, clarify** (`ranking.py`, `explain.py`): weighted sum of source score, embedding similarity and rule score. Explanations may only cite synonyms/hypernyms that exist in WordNet (LLM claims are verified, otherwise a template built from WordNet is used). If the top two are nearly tied, one clarifying question is generated.

## Setup

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('wordnet')"   # also downloaded automatically on first run
```

Optional LLM (the team has not fixed a model yet, so none is hard-coded):

```bash
export ANTHROPIC_API_KEY=...
export WORDFINDER_MODEL=<model name>
```

Without these the system still runs using Datamuse, WordNet retrieval and the heuristics.

## Run

```bash
python -m wordfinder "the fear of heights, starts with a-c" --sentence "She never looked down from the balcony because of her ___."
python app.py            # web UI on http://localhost:5000
python -m unittest discover -s tests
```

## Evaluation

`python eval/run_eval.py data/sample_testset.jsonl` compares four variants (LLM only, LLM + Datamuse,
LLM + WordNet, full) on top-1/3/10 accuracy. `data/sample_testset.jsonl` has only six example items so the
script can be tried; the team still needs to write the real test set.

`eval/build_testset.py` can generate items from WordNet glosses, but those are **circular** for any system that
retrieves over WordNet definitions (the description is the answer's own definition), so `run_eval.py` skips them by
default. Paraphrase them or use human-written items for headline numbers.

## Status and known limits

- Unit tests (`tests/`) run on a small hand-written lexicon with a fake LLM and a fake Datamuse session. They check the pipeline logic.
- **Not yet run end to end** against real WordNet via NLTK, the live Datamuse API, or a real LLM: these were not reachable from the environment where this code was written. Run the CLI once on your machine before relying on it, and expect to tune the weights in `ranking.py` and the tie margin.
- Embeddings are TF-IDF over definitions, which is weak for loose descriptions. Plug in `SentenceTransformerEmbedder` (or another dense model) when a model is chosen.
- Morphology is rule-based: irregular forms beyond a short list and consonant doubling ("jogged") are not handled.
- WordNet has little slang and few recent words.
- Not implemented yet: constrained decoding (stretch goal).
