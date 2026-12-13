# Word Finder

A neurosymbolic tip-of-the-tongue assistant for CMSC 412/612.

**Team (Group 2):** Rachel Gaff, Maalini Srinivasan, Aryan Damaraju

**Repository:** https://github.com/aryandamaraju/word-finder

## Contents

- [Project description](#project-description)
- [Related work](#related-work)
- [Setup](#setup)
- [Run](#run)
- [Front end](#front-end)
- [System diagram](#system-diagram)
- [Backend architecture](#backend-architecture)
- [Backend details](#backend-details)
- [Ranking and display notes](#ranking-and-display-notes)
- [Feedback addressed](#feedback-addressed)
- [Evaluation](#evaluation)
- [Results](#results)
- [Status and known limits](#status-and-known-limits)
- [Next steps](#next-steps)
- [Team members](#team-members)
- [LLM use statements](#llm-use-statements)
- [References](#references)

## Project description

We created Word Finder to help people who know what they want to say but cannot remember the exact word. Users
can describe the word and optionally enter a sentence with a blank (`___`). Our system returns a ranked list of
words that match the description and fit into the sentence. For each suggestion, we show its part of speech,
score, source, a short explanation based on its dictionary definition, and the completed sentence. If the top
two words have similar scores, we ask a clarifying question to help narrow down the results.

We took a **neurosymbolic** approach by combining an LLM with WordNet and grammar rules. We wanted to use the
LLM because it is good at understanding vague descriptions, but it can sometimes make up words or ignore the
hints given by the user. Here is how we address this:

- Simple rules and the LLM extract **constraints** (part of speech, word form, first letter).
- The LLM proposes candidate words. The **Datamuse API** and a **similarity search over WordNet definitions**
  add more candidates.
- A **WordNet rule engine** (ordinary code we wrote) removes words that are not real words, break the letter
  hint, or have the wrong part of speech, and scores the rest.
- Explanations are **grounded in WordNet**: every synonym or broader term the LLM claims is checked against
  WordNet, and a WordNet template is used if a claim is not there.
- The LLM is given **worked examples** (few-shot prompting) so it answers in the right format.

Unlike existing reverse dictionaries, our system also looks at how the word fits into the sentence the user
provides. We use WordNet to check the suggestions instead of just accepting whatever the LLM returns. We also
give the user a chance to narrow down the results by answering a question.

## Related work

We looked at OneLook Reverse Dictionary and Datamuse, which allow users to find words based on meaning,
spelling, or sound. We wanted to build on this by taking the grammar of the sentence into account and asking
clarifying questions. Hill et al. (2016) used neural models to match definitions to words, while Yan et al.
(2020) used BERT for reverse dictionary tasks. Both relate to how we search for similar WordNet definitions. We
also looked at work on tip-of-the-tongue retrieval by Bhargav et al. (2022) and Arguello et al. (2026), which
helped us understand how to find words from vague descriptions.

## Setup

Requires Python 3.

```bash
pip install -r requirements.txt
pip install openai                                   # needed for the LLM
python -c "import nltk; nltk.download('wordnet')"   # also downloaded automatically on first run
```

```bash
export OPENAI_API_KEY=...
export WORDFINDER_MODEL=gpt-4o-mini
# optional dense embeddings (pip install sentence-transformers):
export WORDFINDER_EMBEDDER=all-MiniLM-L6-v2
```

Without `OPENAI_API_KEY` and `WORDFINDER_MODEL` the system still runs: constraints come from the rule-based
heuristics and candidates come from Datamuse and WordNet only.

## Run

```bash
python app.py            # web UI on http://localhost:5000 (warms WordNet and the index before serving)
python -m wordfinder "the fear of heights, starts with a-c" --sentence "She never looked down from the balcony because of her ___."
python -m unittest discover -s tests
```

The command-line tool also takes `--no-llm` and `--no-datamuse`, and asks the clarifying question in the
terminal when there is one.

## Front end

The web page has two text boxes and a **Find word** button.

1. In the first box the user describes the word, and can add hints such as "starts with a-c".
2. In the second box they can paste the sentence they are writing, marking the blank with `___`.

The page then shows:

- **Suggestions:** up to five ranked words. Each shows the word, its part of speech, its score, which sources
  proposed it (LLM, Datamuse, retrieval), a one-line explanation, and the user's sentence with the word filled
  in. Weak results (below 60% of the top score) are hidden.
- **"What the WordNet rules did" panel:** the constraints that were enforced, the LLM's raw proposals (green =
  survived, struck out = rejected), and the rule that rejected each candidate.
- **Clarifying question:** when the top two candidates are nearly tied, a side panel ("Not it? Quick question")
  shows one multiple-choice question, such as "Is the word a noun or a verb?". Clicking an option re-ranks the
  list without re-running the pipeline.
- **Warning banner:** if the LLM call fails (bad key, no credits, rate limit), a red warning says so instead of
  silently falling back to Datamuse and WordNet.

## System diagram

![Word Finder UML activity diagram](docs/system_diagram.drawio.svg)

*Figure 1. UML activity diagram of the final system: one request, plus the optional clarifying question.*

## Backend architecture

We use Flask (`app.py`) to pass the user's description and sentence to `WordFinder.find()`
(`wordfinder/pipeline.py`). This function goes through the four steps below and returns the ranked
suggestions. We also use it for the command-line tool and evaluation scripts. When a user answers a clarifying
question, `/api/answer` re-ranks the cached results from `/api/find`.

1. **Constraint extraction** (`llm.py`). The sentence slot and the description say what the answer must look
   like: its part of speech, its word form (plural, past tense and so on), and any first-letter hint. Rules
   read the words around the blank (for example "to ___" means a verb, "her ___" means a noun), and the LLM
   refines the result. If the LLM is missing or returns bad JSON, the rule-based result is used. A first-letter
   hint typed by the user always wins over the LLM's reading.
2. **Candidate generation** (`llm.py`, `datamuse.py`, `embeddings.py`). Three independent sources add
   candidates, merged into one entry per word:
   - the **LLM** proposes up to 10 words with a confidence for each;
   - the **Datamuse API** returns words with a similar meaning;
   - a **similarity search over WordNet definitions** (TF-IDF by default, dense embeddings optional) returns
     the 15 words whose definitions are closest to the description, filtered by part of speech and first letter.
3. **WordNet rule engine** (`rules.py`). This is the symbolic part. Every candidate must be a real WordNet
   entry, start with an allowed letter, and have a sense with the part of speech the blank needs. Failing
   candidates are removed and the reason is recorded. For the rest, the engine picks the sense closest to the
   description and scores how well that sense's WordNet facts (definition, synonyms, broader terms) cover it.
4. **Rank, explain, clarify** (`ranking.py`, `explain.py`). Words the LLM proposed and the rules accepted come
   first, in the LLM's own confidence order; words only Datamuse or retrieval found come after them (see
   [Ranking and display notes](#ranking-and-display-notes)). The top results get an explanation built from
   WordNet facts, which is checked against WordNet. If the top two candidates are nearly tied, one clarifying
   question is generated.

For each LLM call, we use few-shot prompting. `fewshot.py` selects the three most similar examples from
`wordfinder/prompt_examples.jsonl` and passes them in as previous conversation turns. We also wrote a unit test
to make sure none of the evaluation target words are used in these examples.

The first two stages are mostly neural, while the third stage is symbolic. Since we wrote the rules ourselves,
we can turn different parts of the system off to compare the four versions in our [evaluation](#evaluation).

## Backend details

**Data.** WordNet 3.0 is free through NLTK. It has roughly 155,000 words grouped into about 117,000 synsets
(sets of synonyms); each entry has a part of speech, a definition, synonyms, and links to other entries such as
broader terms (hypernyms). For the retrieval step we index single-word WordNet entries by their definitions and
synonyms. WordNet has little slang and few recent words, which we treat as a limitation. Datamuse is a free web
service that needs no key; we send it the description as a meaning query (`ml=`), plus the first letter
(`sp=`) and the words next to the blank (`lc=`, `rc=`) when we have them. If Datamuse fails, the system keeps
working without it.

**Test data.** We could not find an existing test set that used the same input format as our project, so we
created our own. `data/sample_testset.jsonl` contains 55 manually prepared items, each with a description, an
optional sentence, and the correct word. `eval/sweep_weights.py` splits the data into a tuning half and a
held-out half. We can also generate test cases from WordNet definitions using `eval/build_testset.py`, but we do
not include them in our reported results because our system already searches those definitions.

**Prompts** (`wordfinder/prompts.py`). We use prompting only; the model is never trained or fine-tuned.

- *Constraints:* "You help find a word the user cannot remember. Read the description and the sentence. Return
  JSON with keys: pos, form, first_letter, category. Use null if unknown. Do not guess the word itself."
- *Candidates:* "Given the description and constraints, list 10 candidate words that fit the blank. Return
  JSON: [{word, confidence}]. Output single words only, in their base (dictionary) form."
- *Explanation:* "Explain in one sentence why the word fits, using ONLY the WordNet facts provided. List every
  synonym or hypernym you mention in claims. If the facts do not support the word, say so."

**Worked examples.** The knowledge store has 33 worked examples (14 constraint, 9 candidate, 10 explanation),
written from development cases only; no test item is used as an example.

**Models.** We use OpenAI's `gpt-4o-mini` with a temperature of 0 to reduce variation in its responses. By
default, we use TF-IDF from scikit-learn for similarity search, so no additional model download is needed. We
can also use a sentence-transformers model by setting `WORDFINDER_EMBEDDER`. We wrote the rule engine ourselves
rather than training a model for it.

## Ranking and display notes

- **Verify-then-backfill ranking.** When we ran `eval/diagnose.py` after our first full evaluation, we found Datamuse and retrieval words beating the LLM's correct answer, because the rule and embedding scores measure word overlap with the description, which is what retrieval selects on. Now the LLM proposes, the WordNet rules verify, and retrieval/Datamuse backfill: accepted LLM words keep the LLM's own order (the rule score is only a tiebreak), and words only Datamuse/retrieval found come after them. With this approach, the full pipeline differs from the LLM alone only where a rule rejects a word. If the LLM returns nothing, ranking falls back to balanced weights (`NO_LLM_WEIGHTS`: 0.3 source + 0.4 similarity + 0.3 rule score), which we also use to rank the remaining words.
- **Adjective/adverb slots.** A slot read as adjective also accepts adverbs (and vice versa) at a lower rule score: "wrapped it very ___" takes an adverb, but the heuristic reads "very ___" as an adjective slot.
- **Fair evaluation.** The LLM runs at temperature 0, and every eval script caches LLM and Datamuse answers (`wordfinder/caching.py`), so all variants rank the same candidates. Before, each variant made its own LLM calls and got different answers.
- **Datamuse discount.** Datamuse scores are normalised so its best hit is always 1.0, even for a poor match. A candidate proposed only by Datamuse gets half that source score; it keeps the full score when the LLM or retrieval also proposed it (`Candidate.source_score`). `Weights.datamuse_alone` sets that discount (0.5 in the no-LLM fallback weights; irrelevant when the LLM answers, since Datamuse-only words then rank after all LLM words).
- **Weight tuning.** `eval/sweep_weights.py` searches the weights, but tuned weights did worse on held-out items, so the defaults are kept. The eval and sweep skip LLM explanations (`explain_results=False`) and cache LLM/Datamuse answers, so a full sweep costs about one pass of API calls.
- **Explanations and display.** Results scoring below 60% of the top result get no LLM explanation (`EXPLAIN_FRACTION` in `pipeline.py`) and are hidden in the web UI (`DISPLAY_FRACTION` in `app.py`). The ranking used by the eval is unchanged. Both thresholds are hand-set.
- **Clarifying question.** Asked when the top two scores are within 0.05. It splits the top four candidates by part of speech, or else by their first WordNet hypernym ("Is it a kind of X or Y?"); if neither splits them, no question is asked. The chosen option adds 0.25 to the matching words and the list is re-sorted. It is asked at most once.
- **LLM failures.** If an LLM call fails (no credits, bad key, rate limit) the UI shows a red warning with the error instead of silently falling back to Datamuse and WordNet.

## Feedback addressed

**From the proposal.**

- *Scoring.* We explained each score separately. The ranking has since changed (see
  [Ranking and display notes](#ranking-and-display-notes)): the fixed 0.3/0.4/0.3 blend is now only used for
  words the LLM did not propose and when there is no LLM, because the blend let retrieval words push out the
  LLM's correct answer.
- *WordNet rule engine.* We wrote the rule engine ourselves using WordNet's definitions, synonyms, parts of
  speech and word relations. The first three rules (real word, first letter, part of speech) are hard filters,
  not score penalties: a failing word is removed and the reason is recorded (and shown in the web UI).
- *Candidate generation.* Candidates come from three independent sources (LLM, Datamuse, WordNet retrieval).
  Retrieval candidates come straight from WordNet, not from the LLM.
- *RAG.* WordNet is the external knowledge source. Candidate senses are retrieved from WordNet, and the LLM is
  given their definitions, synonyms and hypernyms to write explanations. It must list every synonym or hypernym
  it mentions; these are checked against WordNet, and a WordNet template is used if any claim is unsupported.
- *Number of suggestions.* The UI shows up to five suggestions; internally at least ten are kept so we can
  measure top-1, top-3 and top-10 accuracy.
- *Clarifying questions.* The proposal mentioned both one question and a loop. We implemented one question,
  chosen from WordNet information (part of speech or broader category), with a deterministic re-rank.

**From the progress report.**

- *Part-of-speech bug.* Suggestions sometimes had a different part of speech from the one the sentence needed.
  This is fixed: all ranked suggestions now have the expected part of speech (with the adjective/adverb
  exception described above).
- *Untested pieces.* The live Datamuse connection and a real LLM (`gpt-4o-mini`) are now connected and tested
  end to end, the clarifying question works in the web page, the test set has 55 items, the worked examples
  are in the prompts, and the four-version comparison has been run (see [Results](#results)).

## Evaluation

`python eval/run_eval.py data/sample_testset.jsonl` compares four variants (LLM only, LLM + Datamuse,
LLM + WordNet, full) on top-1/3/10 accuracy, plus an embedding-based similarity score between the top answer
and the target. `data/sample_testset.jsonl` has 55 hand-written items. A unit test checks that none of the
target words appear in the few-shot store (`prompt_examples.jsonl`).

`eval/build_testset.py` auto-generates more items from WordNet glosses,
but each description is just the target word's own dictionary definition — **circular** for a system that
searches WordNet definitions. `run_eval.py` excludes these (`source="wordnet_gloss"`) by default.

### Constraint test

`python eval/run_constraint_eval.py data/sample_testset.jsonl` adds a letter constraint to each description and compares the LLM alone with the full pipeline. Settings: `exact` (the target's first letter), `range` (a three-letter range containing it), and `stress` (a letter the target does not start with, so the model has to stretch; no gold answer). It reports accuracy where measurable, and how often the top 5 break the letter, contain a non-word, or have the wrong part of speech for the sentence slot. We included this test because accuracy alone does not show whether the suggestions follow the user's constraints.

### Diagnosing misses

`python eval/diagnose.py data/sample_testset.jsonl` runs the full pipeline once and, for every item it gets wrong, says whether the target was never proposed, rejected by a rule (with the reason), or outranked (with both candidates' score components). `eval/sweep_weights.py` also reports the LLM-only baseline on the same held-out half.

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

**What we found.** Adding the symbolic rules did not lower accuracy on our test set. The full pipeline had the same accuracy as the LLM alone in every setting, but it followed the constraints more consistently. In the stress test, the LLM alone ignored the letter constraint in its first suggestion 35% of the time and in at least one of its top five suggestions 44% of the time. It also returned non-words or words with the wrong part of speech on up to 11% of the items. We did not see any of these issues with the full pipeline, and it always returned at least one suggestion. Our test set only has 55 items, so each item accounts for about 2 percentage points.

**Changes we made to the ranking.** Originally, we combined the LLM, Datamuse, retrieval, rule and embedding scores using a weighted sum. However, when we ran our evaluation, we found that the full pipeline performed much worse than the LLM alone:

| Run | llm_only top-1 | full top-1 |
|---|---|---|
| 1: balanced weights; Datamuse's top hit always scored 1.0 | 0.73 | 0.25 |
| 2: Datamuse-only words discounted | 0.71 | 0.40 |
| 3: LLM-first weights (held-out half, 27 items) | 0.70 | 0.63 |
| 4: verify-then-backfill, shared cached LLM answers | 0.73 | 0.73 |

After running `eval/diagnose.py`, we found that Datamuse and retrieval candidates were getting high rule and embedding scores because those scores reward overlap with the description. This pushed the correct LLM answer down in 31 out of 55 cases. We tried tuning the weights, but the top-1 accuracy on the held-out half was only 0.56. Instead, we decided to keep the LLM's ranking and use the rules to remove candidates that did not meet the constraints. We also changed our evaluation to reuse cached LLM responses, since the first two runs made separate LLM calls for each version.

## Status and known limits

- The system runs end to end against real WordNet via NLTK, the live Datamuse API, and a real LLM (`gpt-4o-mini`).
- 53 unit tests (`tests/`) pass. They run on a small hand-written lexicon with a fake LLM and a fake Datamuse session, and check the pipeline logic, the rules, the few-shot store, the clarifying question and the Flask endpoints.
- We fixed an issue that occurred when multiple requests tried to load WordNet for the first time: loads are locked, `app.py` builds the finder and index once before serving, and tests cover concurrent first requests.
- The clarifying-question tie margin (0.05), its answer boost (0.25) and the 60% display/explanation thresholds were chosen manually and have not been tuned.
- Embeddings are TF-IDF over definitions by default, which is weak for loose descriptions. Set `WORDFINDER_EMBEDDER` to a sentence-transformers model name to use dense embeddings.
- Morphology is rule-based: irregular forms beyond a short list and consonant doubling ("jogged") are not handled.
- WordNet has little slang and few recent words.
- Not implemented: constrained decoding, where the LLM follows the constraints while it generates instead of being filtered afterward (stretch goal).

## Next steps

- Test variations of the prompts in `prompts.py` and the worked examples in `wordfinder/prompt_examples.jsonl` to see what actually improves `gpt-4o-mini`'s output.
- Evaluate the clarifying question on the test set (how often it triggers, whether answering it improves top-1 accuracy) and on edge cases, and tune its tie margin and answer boost from those results.
- Run the evaluation with dense embeddings (`WORDFINDER_EMBEDDER`) and report both.
- Write more test items, especially ones the LLM gets wrong, so the comparison between variants has more room to show differences.
- As a stretch goal, we would like to try constrained decoding.

## Team members

**Rachel Gaff**
- Created the demo video for the project milestone.
- Wrote the few-shot prompting component, which shows the LLM examples of how to format its output; added more prompt examples and few-shot tests.
- Fixed the part-of-speech bug from the previous milestone's feedback, so all ranked suggestions now have the expected part of speech.
- Switched the app to the OpenAI API with `gpt-4o-mini`.
- Expanded the evaluation test set and created the embedding-based similarity metric (cosine similarity between two WordNet words), as discussed in class.

**Maalini Srinivasan**
- Created the final UML activity diagram: converted our original flowchart into UML notation using start/end nodes and guarded decisions, and added more detail about the constraints, rejected candidates, and how explanations are checked against WordNet.
- Implemented the clarifying question feature and its front end. When the top two candidates have similar scores, the user can answer a question in a side panel and the results are re-ranked. Also wrote tests for ties, re-ranking, and the `/api/answer` endpoint.
- Combined our previous milestone documents and updated the README to reflect the final version of our project.

**Aryan Damaraju**
- Wrote the backend, the web page, the tests and the repository setup: WordNet loading and search, the rule engine, ranking, and the Datamuse and LLM code.
- Finished the pipeline: working web interface, command-line tool, unit tests and evaluation scripts.
- Diagnosed why the full pipeline did worse than the LLM alone and changed the ranking to verify-then-backfill; added the rules panel, cached evaluation, the hard-constraint evaluation, the letter-hint parsing fix and the final results.

## LLM use statements

**Progress report.** Claude was used to generate a commit message summarizing changes to `test_wordfinder.py`,
`explain.py`, `fewshot.py`, `llm.py`, `pipeline.py` and `prompt_examples.jsonl`. The prompt was: "I made changes
in the following files: test_wordfinder.py, explain.py, fewshot.py, llm.py, pipeline.py, prompt_examples.jsonl.
Please generate a commit message to briefly summarize these changes and commit them." Claude was also used to
search the web for the related-work sources, which we checked against their abstracts. The project idea and
design decisions are ours, made with the feedback from the proposal.

**Milestone 3.** Claude was used to generate additional rows for `data/sample_testset.jsonl`. The prompt was:
"Generate additional test set entries in the sample_testset.json file. They should cover a variety of cases the
LLM would need to address, including parts of speech, varying descriptions, and varying blanks placed in
sentences." Claude generated 18 additional rows, which we used for evaluations.

**Final submission.** Claude (Claude Code) was used to combine our earlier milestone documents into this README
and update it to match the final code. We checked the content against the code and our own understanding of the
system. ChatGPT was also used to revise the wording of the README.

## References

- Arguello, J., Diaz, F., Fröbe, M., Kim, T. E., and Mitra, B. (2026). Overview of the TREC 2025 Tip-of-the-Tongue track. arXiv:2601.20671.
- Bhargav, S., Sidiropoulos, G., and Kanoulas, E. (2022). "It's on the Tip of My Tongue": A New Dataset for Known-Item Retrieval. In *Proceedings of WSDM '22*, pages 48-56. ACM.
- Datamuse. Datamuse API: a word-finding query engine. https://www.datamuse.com/api/
- Hill, F., Cho, K., Korhonen, A., and Bengio, Y. (2016). Learning to Understand Phrases by Embedding the Dictionary. *Transactions of the ACL*, 4.
- Miller, G. A. (1995). WordNet: A Lexical Database for English. *Communications of the ACM*, 38(11).
- Yan, H., Li, X., Qiu, X., and Deng, B. (2020). BERT for Monolingual and Cross-Lingual Reverse Dictionary. *Findings of EMNLP 2020*.
