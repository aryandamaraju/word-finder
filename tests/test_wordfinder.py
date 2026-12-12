import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fixtures import make_lexicon  # noqa: E402

from wordfinder.datamuse import DatamuseClient, context_words  # noqa: E402
from wordfinder.embeddings import TfidfEmbedder  # noqa: E402
from wordfinder.explain import template_explanation, verify_claims  # noqa: E402
from wordfinder.fewshot import ExampleStore, format_user  # noqa: E402
from wordfinder.llm import LLM, heuristic_constraints, parse_first_letters, parse_json  # noqa: E402
from wordfinder.morphology import inflect, lemma_guesses  # noqa: E402
from wordfinder.pipeline import VARIANTS, WordFinder, fill_blank  # noqa: E402
from wordfinder.ranking import apply_answer  # noqa: E402
from wordfinder.types import Candidate, Constraints, Question, Result, Sense  # noqa: E402


class FakeLLM(LLM):
    """Returns canned JSON keyed on which prompt it receives."""

    def __init__(self, proposals, explain_claims=None, pos="n"):
        self.proposals, self.explain_claims, self.pos = proposals, explain_claims, pos

    def complete(self, system, user, examples=()):
        if "Return JSON with keys: pos" in system:
            return '```json\n{"pos": "%s", "form": "base", "first_letter": null, "category": "fear"}\n```' % self.pos
        if "candidate words" in system:
            return json.dumps([{"word": w, "confidence": c} for w, c in self.proposals])
        return json.dumps({"explanation": "It means fear of heights.", "claims": self.explain_claims or []})


class FakeResponse:
    def __init__(self, data, status=200):
        self._data, self.status_code = data, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError("http error")

    def json(self):
        return self._data


class FakeSession:
    def __init__(self, data=None, fail=False):
        self.data, self.fail, self.last_params = data or [], fail, None

    def get(self, url, params=None, timeout=None):
        self.last_params = params
        if self.fail:
            raise ConnectionError("blocked")
        return FakeResponse(self.data)


def make_finder(llm=None, datamuse=None):
    return WordFinder(make_lexicon(), TfidfEmbedder(), llm=llm, datamuse=datamuse)


class ConstraintTests(unittest.TestCase):
    def test_first_letter_range_and_single(self):
        self.assertEqual(parse_first_letters("fear of heights, starts with a-c"), "abc")
        self.assertEqual(parse_first_letters("begins with the letter p"), "p")
        self.assertIsNone(parse_first_letters("fear of heights"))

    def test_slot_heuristics(self):
        self.assertEqual(heuristic_constraints("x", "He wants to ___ home.").pos, "v")
        self.assertEqual(heuristic_constraints("x", "She has a ___.").pos, "n")
        self.assertEqual(heuristic_constraints("x", "It was very ___ today").pos, "a")
        self.assertIsNone(heuristic_constraints("x", "It was ___ today").pos)
        self.assertIsNone(heuristic_constraints("x", None).pos)

    def test_linking_verb_slot_takes_adjective(self):
        self.assertEqual(heuristic_constraints("x", "She was feeling ___.").pos, "a")
        self.assertEqual(heuristic_constraints("x", "He looked ___ after the news.").pos, "a")
        self.assertEqual(heuristic_constraints("x", "The soup tasted ___.").pos, "a")

    def test_parse_json_handles_fences_and_noise(self):
        self.assertEqual(parse_json('sure!\n```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(parse_json('text [1, 2] more'), [1, 2])
        self.assertIsNone(parse_json("no json here"))


class MorphologyTests(unittest.TestCase):
    def test_inflect(self):
        self.assertEqual(inflect("phobia", "n", "plural"), "phobias")
        self.assertEqual(inflect("city", "n", "plural"), "cities")
        self.assertEqual(inflect("box", "n", "plural"), "boxes")
        self.assertEqual(inflect("jog", "v", "past"), "joged")  # known limitation: no consonant doubling
        self.assertEqual(inflect("hope", "v", "gerund"), "hoping")
        self.assertEqual(inflect("run", "v", "past"), "ran")
        self.assertEqual(inflect("glad", "a", "plural"), "glad")

    def test_lemma_guesses(self):
        self.assertIn("phobia", lemma_guesses("phobias"))
        self.assertIn("carry", lemma_guesses("carried"))


class DatamuseTests(unittest.TestCase):
    def test_context_words(self):
        self.assertEqual(context_words("She has a ___ of heights."), ("a", "of"))
        self.assertEqual(context_words(None), (None, None))

    def test_query_and_parse(self):
        s = FakeSession([{"word": "acrophobia", "score": 90}, {"word": "two words", "score": 5}])
        out = DatamuseClient(session=s).words("fear of heights", "a ___ of", first_letters="a")
        self.assertEqual(out, [("acrophobia", 90.0)])
        self.assertEqual(s.last_params["sp"], "a*")
        self.assertEqual(s.last_params["lc"], "a")

    def test_failure_returns_empty(self):
        self.assertEqual(DatamuseClient(session=FakeSession(fail=True)).words("x"), [])


class RuleTests(unittest.TestCase):
    def setUp(self):
        self.f = make_finder()
        self.f.embedder.fit([s.gloss for s in self.f.lexicon.all_senses()])

    def check(self, word, constraints, desc="fear of heights"):
        return self.f.rules.check(Candidate(word=word), desc, constraints)

    def test_rejects_non_words(self):
        c = self.check("blorptastic", Constraints())
        self.assertFalse(c.passed)
        self.assertIn("not a word", c.rejected_because)

    def test_rejects_wrong_pos(self):
        c = self.check("joyful", Constraints(pos="v"))
        self.assertFalse(c.passed)
        self.assertIn("verb", c.rejected_because)

    def test_rejects_wrong_first_letter(self):
        self.assertFalse(self.check("vertigo", Constraints(first_letters="abc")).passed)
        self.assertTrue(self.check("acrophobia", Constraints(first_letters="abc")).passed)

    def test_picks_matching_sense_and_scores(self):
        c = self.check("sprint", Constraints(pos="v"), desc="run at full speed over a short distance")
        self.assertTrue(c.passed)
        self.assertEqual(c.sense.pos, "v")
        self.assertGreater(c.rule_score, 0.5)

    def test_inflected_candidate_resolves_to_lemma(self):
        c = self.check("phobias", Constraints())
        self.assertTrue(c.passed)
        self.assertEqual(c.sense.lemma, "phobia")


class ExplanationTests(unittest.TestCase):
    sense = Sense("acrophobia", "n", "fear of heights", ("heights-fear",), ("phobia",))

    def test_template_uses_only_lexicon_facts(self):
        text = template_explanation(self.sense)
        self.assertIn("fear of heights", text)
        self.assertIn("phobia", text)

    def test_verify_claims(self):
        self.assertTrue(verify_claims([{"relation": "hypernym", "word": "Phobia"}], self.sense))
        self.assertFalse(verify_claims([{"relation": "hypernym", "word": "disease"}], self.sense))
        self.assertFalse(verify_claims([{"relation": "antonym", "word": "x"}], self.sense))
        self.assertFalse(verify_claims("nope", self.sense))


class FewShotTests(unittest.TestCase):
    def make_store(self, examples):
        f = tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False, encoding="utf-8")
        for ex in examples:
            f.write(json.dumps(ex) + "\n")
        f.close()
        self.addCleanup(os.remove, f.name)
        return ExampleStore(path=f.name)

    def test_loads_the_real_knowledge_store(self):
        store = ExampleStore()
        self.assertGreater(len(store.examples), 0)
        for ex in store.examples:
            self.assertIn(ex["task"], ("constraints", "propose", "explain"))
            self.assertIn("description", ex["input"])

    def test_real_store_retrieves_the_closest_propose_example(self):
        store = ExampleStore()
        turns = store.turns("propose", "in a way that shows you didn't want to", k=1)
        self.assertIn("reluctantly", turns[0][1])

    def test_turns_only_returns_the_requested_task(self):
        store = self.make_store([
            {"task": "constraints", "input": {"description": "fear of heights", "sentence": None},
             "output": {"pos": "n"}},
            {"task": "propose", "input": {"description": "fear of heights", "sentence": None, "constraints": {}},
             "output": []},
        ])
        turns = store.turns("constraints", "fear of heights")
        self.assertEqual(len(turns), 1)
        self.assertIn("fear of heights", turns[0][0])

    def test_turns_respects_k(self):
        examples = [
            {"task": "constraints", "input": {"description": f"topic number {i} about fear", "sentence": None},
             "output": {"pos": "n"}}
            for i in range(5)
        ]
        store = self.make_store(examples)
        self.assertEqual(len(store.turns("constraints", "fear", k=2)), 2)

    def test_most_similar_example_sits_last_next_to_the_real_question(self):
        store = self.make_store([
            {"task": "constraints", "input": {"description": "something about cooking pasta", "sentence": None},
             "output": {"pos": "n"}},
            {"task": "constraints", "input": {"description": "the fear of enclosed spaces", "sentence": None},
             "output": {"pos": "n"}},
        ])
        turns = store.turns("constraints", "the fear of small enclosed spaces", k=2)
        self.assertIn("enclosed spaces", turns[-1][0])

    def test_turns_empty_when_no_examples_for_task(self):
        store = self.make_store([
            {"task": "propose", "input": {"description": "x", "sentence": None, "constraints": {}}, "output": []},
        ])
        self.assertEqual(store.turns("constraints", "anything"), [])

    def test_format_user_defaults_missing_sentence_to_none_placeholder(self):
        text = format_user("constraints", {"description": "fear of heights", "sentence": None})
        self.assertEqual(text, "Description: fear of heights\nSentence: (none)")

    def test_format_user_propose_embeds_constraints_as_json(self):
        text = format_user("propose", {"description": "fear of heights", "sentence": "x ___ y",
                                       "constraints": {"pos": "n"}})
        self.assertIn('"pos": "n"', text)

    def test_format_user_explain_joins_synonyms_and_defaults_empty_to_none(self):
        text = format_user("explain", {"word": "acrophobia", "description": "fear of heights",
                                       "gloss": "a fear of heights", "synonyms": [], "hypernyms": ["phobia"]})
        self.assertIn("Synonyms: (none)", text)
        self.assertIn("Hypernyms: phobia", text)


class PipelineTests(unittest.TestCase):
    DESC = "the fear of heights"
    SENT = "She never looked down from the balcony because of her ___."

    def test_full_pipeline_ranks_target_first(self):
        llm = FakeLLM([("vertigo", 0.6), ("acrophobia", 0.9), ("claustrophobia", 0.4), ("zzzzz", 0.8)])
        dm = DatamuseClient(session=FakeSession([{"word": "acrophobia", "score": 100}, {"word": "vertigo", "score": 50}]))
        res = make_finder(llm, dm).find(self.DESC, self.SENT)
        self.assertEqual(res.ranked[0].word, "acrophobia")
        self.assertIn("zzzzz", [c.word for c in res.rejected])
        self.assertIn("balcony because of her acrophobia.", res.ranked[0].filled_sentence)
        self.assertTrue(res.ranked[0].explanation)

    def test_unsupported_llm_claim_falls_back_to_template(self):
        llm = FakeLLM([("acrophobia", 0.9)], explain_claims=[{"relation": "hypernym", "word": "disease"}])
        res = make_finder(llm).find(self.DESC, self.SENT)
        self.assertNotEqual(res.ranked[0].explanation, "It means fear of heights.")
        self.assertIn("extreme or irrational fear of heights", res.ranked[0].explanation)

    def test_pos_constraint_from_slot_filters_candidates(self):
        res = make_finder(FakeLLM([("sprint", 0.9), ("joyful", 0.9)], pos="v")).find(
            "run very fast", "He had to ___ to catch the train.", use_retrieval=False)
        self.assertEqual([c.word for c in res.ranked], ["sprint"])
        self.assertEqual(res.ranked[0].sense.pos, "v")

    def test_works_without_llm_or_datamuse(self):
        res = make_finder().find(self.DESC)
        self.assertIn("acrophobia", [c.word for c in res.ranked[:3]])

    def test_variants_change_behaviour(self):
        llm = FakeLLM([("zzzzz", 1.0), ("acrophobia", 0.5)])
        f = make_finder(llm)
        llm_only = f.find(self.DESC, **VARIANTS["llm_only"])
        self.assertEqual(llm_only.ranked[0].word, "zzzzz")  # nothing checks it
        full = f.find(self.DESC, **VARIANTS["full"])
        self.assertNotIn("zzzzz", [c.word for c in full.ranked])

    def test_clarifying_question_when_tied_and_answer_reranks(self):
        f = make_finder()
        res = f.find("an extreme fear", use_retrieval=True)
        # force a tie to exercise the question logic deterministically
        for c in res.ranked:
            c.score = 0.5
        from wordfinder.ranking import clarifying_question

        q = clarifying_question(res.ranked)
        self.assertIsNotNone(q)
        option = list(q.options)[0]
        reranked = apply_answer(res.ranked, q, option)
        self.assertIn(reranked[0].word, q.options[option])

    def test_fill_blank(self):
        self.assertEqual(fill_blank("a ___ day", "sunny"), "a sunny day")
        self.assertEqual(fill_blank(None, "x"), "")


class AppTests(unittest.TestCase):
    def test_flask_endpoints(self):
        from app import create_app

        client = create_app(make_finder(FakeLLM([("acrophobia", 0.9)]))).test_client()
        self.assertEqual(client.get("/").status_code, 200)
        r = client.post("/api/find", json={"description": "the fear of heights", "sentence": "her ___."})
        data = r.get_json()
        self.assertEqual(data["results"][0]["word"], "acrophobia")

    def test_answer_reranks_cached_result_without_rerunning(self):
        """/api/answer must re-rank the exact Result from /api/find, not run find() again."""
        from app import create_app

        calls = {"find": 0, "answer": []}

        class FakeFinder:
            def find(self, description, sentence=None):
                calls["find"] += 1
                q = Question("Is it a noun or a verb?", {"a noun": ["x"], "a verb": ["y"]})
                return Result(constraints=Constraints(), ranked=[Candidate(word="x")],
                              rejected=[], question=q)

            def answer(self, result, option):
                calls["answer"].append((result, option))
                result.question = None
                return result

        client = create_app(FakeFinder()).test_client()
        find = client.post("/api/find", json={"description": "d"}).get_json()
        rid = find["request_id"]
        self.assertIsNotNone(rid)
        self.assertIsNotNone(find["question"])

        ans = client.post("/api/answer", json={"request_id": rid, "option": "a noun"}).get_json()
        # find() ran exactly once: the answer re-used the cached result object.
        self.assertEqual(calls["find"], 1)
        self.assertEqual(len(calls["answer"]), 1)
        self.assertIsNone(ans["question"])
        self.assertEqual(ans["request_id"], rid)

    def test_answer_with_unknown_id_falls_back_to_fresh_run(self):
        from app import create_app

        client = create_app(make_finder(FakeLLM([("acrophobia", 0.9)]))).test_client()
        r = client.post("/api/answer", json={"request_id": "bogus", "description": "the fear of heights"})
        self.assertEqual(r.status_code, 200)
        self.assertIsNotNone(r.get_json()["request_id"])


class TransparencyTests(unittest.TestCase):
    def test_api_exposes_raw_llm_output_and_rejections(self):
        from app import create_app

        llm = FakeLLM([("acrophobia", 0.9), ("zzzzz", 0.8)])
        client = create_app(make_finder(llm)).test_client()
        data = client.post("/api/find", json={"description": "the fear of heights"}).get_json()
        self.assertEqual([o["word"] for o in data["llm_raw"]], ["acrophobia", "zzzzz"])
        rejected = {r["word"]: r["reason"] for r in data["rejected"]}
        self.assertIn("zzzzz", rejected)
        self.assertTrue(rejected["zzzzz"])
        self.assertIn("pos", data["constraints"])
        self.assertIn("llm", data["results"][0]["sources"])


class ConcurrencyTests(unittest.TestCase):
    def test_index_is_built_once_under_concurrent_first_requests(self):
        import threading
        import time

        from wordfinder.embeddings import TfidfEmbedder
        from wordfinder.pipeline import WordFinder
        from tests.fixtures import make_lexicon

        class SlowEmbedder(TfidfEmbedder):
            fits = 0

            def fit(self, texts):
                SlowEmbedder.fits += 1
                time.sleep(0.2)  # widen the race window
                super().fit(texts)

        finder = WordFinder(make_lexicon(), SlowEmbedder())
        threads = [threading.Thread(target=lambda: finder.index) for _ in range(6)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual(SlowEmbedder.fits, 1)

    def test_finder_is_built_once_under_concurrent_first_requests(self):
        import threading
        import time
        from unittest import mock

        import wordfinder.factory as factory
        from app import create_app

        built = []

        def slow_build():
            time.sleep(0.2)
            f = make_finder(FakeLLM([("acrophobia", 0.9)]))
            built.append(f)
            return f

        with mock.patch.object(factory, "build_finder", slow_build):
            client = create_app().test_client()
            codes = []
            threads = [threading.Thread(target=lambda: codes.append(
                client.post("/api/find", json={"description": "fear of heights"}).status_code))
                for _ in range(4)]
            [t.start() for t in threads]
            [t.join() for t in threads]
        self.assertEqual(codes, [200] * 4)
        self.assertEqual(len(built), 1)


class LeakageTests(unittest.TestCase):
    def test_no_eval_target_appears_in_prompt_examples(self):
        """The README rule: evaluation target words must never be in the few-shot store."""
        import json
        import re
        from pathlib import Path

        root = Path(__file__).resolve().parent.parent
        store = (root / "wordfinder" / "prompt_examples.jsonl").read_text().lower()
        targets = [json.loads(l)["target"].lower()
                   for l in (root / "data" / "sample_testset.jsonl").read_text().splitlines() if l.strip()]
        leaked = [t for t in targets if re.search(r"\b" + re.escape(t) + r"\b", store)]
        self.assertEqual(leaked, [])


class RankingFixTests(unittest.TestCase):
    def test_datamuse_only_candidate_is_discounted_unless_corroborated(self):
        alone = Candidate(word="a", datamuse=1.0, sources={"datamuse"})
        agreed = Candidate(word="b", datamuse=1.0, sources={"datamuse", "retrieval"})
        self.assertEqual(alone.source_score, 0.5)
        self.assertEqual(agreed.source_score, 1.0)

    def test_llm_failure_is_reported_as_warning(self):
        class BrokenLLM(FakeLLM):
            last_error = None

            def complete(self, system, user, examples=()):
                self.last_error = "RateLimitError: no credits"
                raise RuntimeError("boom")

        res = make_finder(BrokenLLM([])).find("the fear of heights")
        self.assertTrue(res.warnings)
        self.assertIn("no credits", res.warnings[0])

    def test_weak_results_get_no_explanation_and_are_hidden_in_ui(self):
        from app import create_app

        client = create_app(make_finder(FakeLLM([("acrophobia", 0.95)]))).test_client()
        data = client.post("/api/find", json={"description": "the fear of heights"}).get_json()
        self.assertEqual(data["results"][0]["word"], "acrophobia")
        self.assertTrue(data["results"][0]["explanation"])
        top = data["results"][0]["score"]
        self.assertTrue(all(r["score"] >= 0.6 * top for r in data["results"]))
        self.assertEqual(data["warnings"], [])


class EvalSpeedTests(unittest.TestCase):
    def test_explain_results_false_skips_explanations(self):
        res = make_finder(FakeLLM([("acrophobia", 0.9)])).find("the fear of heights", explain_results=False)
        self.assertEqual(res.ranked[0].word, "acrophobia")
        self.assertTrue(all(not c.explanation for c in res.ranked))

    def test_datamuse_alone_weight_is_tunable(self):
        from wordfinder.ranking import Weights, source_score

        c = Candidate(word="x", datamuse=1.0, sources={"datamuse"})
        self.assertEqual(source_score(c, Weights(datamuse_alone=0.25)), 0.25)
        self.assertEqual(source_score(c, Weights(datamuse_alone=1.0)), 1.0)


class LlmFirstRankingTests(unittest.TestCase):
    def test_llm_word_beats_non_llm_word_with_better_overlap_scores(self):
        """The failure seen in the first eval: a retrieval+Datamuse word with strong rule/embed
        scores must not outrank the LLM's confident answer."""
        from wordfinder.ranking import rank

        target = Candidate(word="joyful", llm_conf=0.85, sources={"llm"}, embed_sim=0.0, rule_score=0.5)
        rival = Candidate(word="riant", datamuse=1.0, retrieved=0.44, sources={"datamuse", "retrieval"},
                          embed_sim=0.40, rule_score=1.0)
        self.assertEqual(rank([rival, target])[0].word, "joyful")

    def test_datamuse_cannot_override_llm_confidence(self):
        from wordfinder.ranking import rank

        a = Candidate(word="sleepwalker", llm_conf=0.95, datamuse=0.5, sources={"llm", "datamuse"},
                      rule_score=1.0)
        b = Candidate(word="somnambulist", llm_conf=0.90, datamuse=1.0, sources={"llm", "datamuse"},
                      rule_score=1.0)
        self.assertEqual(rank([b, a])[0].word, "sleepwalker")

    def test_without_llm_candidates_falls_back_to_other_signals(self):
        from wordfinder.ranking import rank

        weak = Candidate(word="weak", datamuse=1.0, sources={"datamuse"}, embed_sim=0.0, rule_score=0.5)
        strong = Candidate(word="strong", retrieved=0.6, sources={"retrieval"}, embed_sim=0.6, rule_score=1.0)
        self.assertEqual(rank([weak, strong])[0].word, "strong")


class VerifyThenBackfillTests(unittest.TestCase):
    def test_rules_do_not_reorder_the_llms_own_answers(self):
        from wordfinder.ranking import rank

        first = Candidate(word="a", llm_conf=0.90, sources={"llm"}, rule_score=0.0)
        second = Candidate(word="b", llm_conf=0.85, sources={"llm"}, rule_score=1.0)
        self.assertEqual([c.word for c in rank([second, first])], ["a", "b"])

    def test_equal_confidence_keeps_llm_list_order_unless_rules_break_tie(self):
        from wordfinder.ranking import rank

        x = Candidate(word="x", llm_conf=0.9, sources={"llm"}, rule_score=0.5)
        y = Candidate(word="y", llm_conf=0.9, sources={"llm"}, rule_score=0.5)
        self.assertEqual([c.word for c in rank([x, y])], ["x", "y"])

    def test_backfill_words_come_after_llm_words(self):
        from wordfinder.ranking import rank

        llm_word = Candidate(word="l", llm_conf=0.2, sources={"llm"})
        backfill = Candidate(word="r", datamuse=1.0, retrieved=0.9, sources={"datamuse", "retrieval"},
                             embed_sim=0.9, rule_score=1.0)
        self.assertEqual(rank([backfill, llm_word])[0].word, "l")

    def test_adverb_accepted_in_adjective_slot(self):
        """ "She wrapped the gift very ___." reads as an adjective slot but takes 'carefully'."""
        from wordfinder.lexicon import InMemoryLexicon
        from wordfinder.rules import RuleEngine
        from wordfinder.embeddings import TfidfEmbedder
        from wordfinder.types import Constraints, Sense

        lex = InMemoryLexicon([Sense("carefully", "r", "with care or attention to detail")])
        emb = TfidfEmbedder()
        emb.fit(["with care or attention to detail", "careful attention"])
        c = RuleEngine(lex, emb).check(Candidate(word="carefully"), "careful attention", Constraints(pos="a"))
        self.assertTrue(c.passed)
        noun_slot = RuleEngine(lex, emb).check(Candidate(word="carefully"), "x", Constraints(pos="n"))
        self.assertFalse(noun_slot.passed)

    def test_eval_cache_gives_every_variant_the_same_llm_answer(self):
        from wordfinder.caching import add_caches

        calls = []

        class CountingLLM(FakeLLM):
            def complete(self, system, user, examples=()):
                calls.append(user)
                return super().complete(system, user, examples)

        finder = add_caches(make_finder(CountingLLM([("acrophobia", 0.9)])))
        finder.find("the fear of heights", explain_results=False)
        n = len(calls)
        finder.find("the fear of heights", explain_results=False, use_rules=False)
        self.assertEqual(len(calls), n)


class LetterHintParsingTests(unittest.TestCase):
    def test_letter_phrasings(self):
        from wordfinder.llm import parse_first_letters as f

        cases = {
            "starts with a": "a", "starts with s": "s", "starts with a-c": "abc",
            "starts with a to c": "abc", "begins with the letter s": "s",
            "starts with a letter from b to d": "bcd",  # used to parse as "a"
            "starts with a letter between m and o": "mno",
            "word that starts with an e": "e",
            "the fear of heights, starts with a-c": "abc",
            "the fear of heights": None,
        }
        for text, want in cases.items():
            self.assertEqual(f(text), want, text)


if __name__ == "__main__":
    unittest.main()
