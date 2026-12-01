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


if __name__ == "__main__":
    unittest.main()
