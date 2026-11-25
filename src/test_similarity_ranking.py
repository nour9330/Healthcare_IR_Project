import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

SRC_FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_FOLDER))

from similarity_ranking import run_similarity_ranking  # noqa: E402


# ----------------------------------------------------------------------
# Helpers: build the inputs from raw documents (any dataset), so the tests
# do not depend on the real outputs/ folder.
# ----------------------------------------------------------------------

def build_inputs(documents):
    """documents: {doc_id: text} -> (positional_index, tfidf_data)"""
    doc_ids = list(documents)
    n = len(doc_ids)

    positional_index = {}
    for doc_id, text in documents.items():
        for position, term in enumerate(text.lower().split(), start=1):
            positional_index.setdefault(term, {}).setdefault(
                doc_id, []).append(position)

    idf, tfidf = {}, {}
    for term, postings in positional_index.items():
        idf[term] = math.log10(n / len(postings))
        tfidf[term] = {
            d: (1 + math.log10(len(postings[d])) if d in postings else 0.0)
            * idf[term]
            for d in doc_ids
        }

    norms = {
        d: math.sqrt(sum(tfidf[t][d] ** 2 for t in tfidf)) for d in doc_ids
    }
    normalized = {
        t: {d: (tfidf[t][d] / norms[d] if norms[d] > 0 else 0.0)
            for d in doc_ids}
        for t in tfidf
    }

    tfidf_data = {"N": n, "doc_ids": doc_ids, "idf": idf,
                  "tfidf": tfidf, "l2_norms": norms,
                  "normalized_tfidf": normalized}
    return positional_index, tfidf_data


def run(documents, queries, **kwargs):
    positional_index, tfidf_data = build_inputs(documents)
    with contextlib.redirect_stdout(io.StringIO()):
        return run_similarity_ranking(
            queries, tfidf_data=tfidf_data,
            positional_index=positional_index,
            output_file=kwargs.pop("output_file", None),
            show=kwargs.pop("show", False), **kwargs)


HEALTHCARE = {
    "d1": "patient care",
    "d2": "patient safety needs careful monitoring",
    "d3": "medical research improves treatment",
    "d4": "medical treatment supports patient recovery",
    "d5": "patient care patient safety medical research patient care",
    "d6": "hospital staff provide patient care",
    "d7": "clinical teams support patient recovery through treatment",
    "d8": "medical research uses patient records and clinical data",
    "d9": "patient monitoring patient monitoring supports care",
    "d10": "health information systems improve patient safety medical "
           "records clinical services",
}


class TestHealthcareReference(unittest.TestCase):
    """Compare with the reference values of the project document."""

    @classmethod
    def setUpClass(cls):
        cls.results = run(HEALTHCARE, ["patient care", "medical research"])

    def test_patient_care_matching_documents(self):
        res = self.results["queries"]["patient care"]
        self.assertEqual(res["matched_documents"], ["d1", "d5", "d6"])

    def test_patient_care_query_vector(self):
        res = self.results["queries"]["patient care"]
        self.assertAlmostEqual(res["query_length"], 0.400562, places=6)
        self.assertAlmostEqual(res["query_vector"]["patient"]["normalized"],
                               0.1142, places=4)
        self.assertAlmostEqual(res["query_vector"]["care"]["normalized"],
                               0.9935, places=4)

    def test_patient_care_similarity_and_ranking(self):
        res = self.results["queries"]["patient care"]
        self.assertAlmostEqual(res["similarity"]["d1"], 1.0, places=4)
        self.assertAlmostEqual(res["similarity"]["d5"], 0.5473, places=3)
        self.assertAlmostEqual(res["similarity"]["d6"], 0.2253, places=4)
        self.assertEqual([r["doc_id"] for r in res["ranking"]],
                         ["d1", "d5", "d6"])

    def test_medical_research_matching_documents(self):
        res = self.results["queries"]["medical research"]
        self.assertEqual(res["matched_documents"], ["d3", "d5", "d8"])

    def test_medical_research_query_vector(self):
        res = self.results["queries"]["medical research"]
        self.assertAlmostEqual(res["query_length"], 0.603342, places=6)
        self.assertAlmostEqual(res["query_vector"]["medical"]["normalized"],
                               0.4989, places=4)
        self.assertAlmostEqual(res["query_vector"]["research"]["normalized"],
                               0.8666, places=4)

    def test_medical_research_similarity_and_ranking(self):
        res = self.results["queries"]["medical research"]
        self.assertAlmostEqual(res["similarity"]["d3"], 0.4715, places=4)
        self.assertAlmostEqual(res["similarity"]["d5"], 0.6325, places=4)
        self.assertAlmostEqual(res["similarity"]["d8"], 0.2970, places=4)
        self.assertEqual([r["doc_id"] for r in res["ranking"]],
                         ["d5", "d3", "d8"])


class TestPhraseMatching(unittest.TestCase):

    def test_phrase_must_be_contiguous_and_in_order(self):
        docs = {"d1": "care patient", "d2": "patient safety care",
                "d3": "patient care", "d4": "other words here"}
        res = run(docs, "patient care")["queries"]["patient care"]
        self.assertEqual(res["matched_documents"], ["d3"])

    def test_phrase_with_no_match_gives_empty_ranking(self):
        res = run(HEALTHCARE, "care medical")["queries"]["care medical"]
        self.assertEqual(res["matched_documents"], [])
        self.assertEqual(res["ranking"], [])

    def test_unknown_term_gives_no_match_and_no_crash(self):
        res = run(HEALTHCARE, "patient banana")["queries"]["patient banana"]
        self.assertEqual(res["matched_documents"], [])

    def test_query_is_case_insensitive(self):
        res = run(HEALTHCARE, "Patient CARE")["queries"]["Patient CARE"]
        self.assertEqual(res["matched_documents"], ["d1", "d5", "d6"])

    def test_three_word_phrase(self):
        res = run(HEALTHCARE, "patient care patient")[
            "queries"]["patient care patient"]
        self.assertEqual(res["matched_documents"], ["d5"])

    def test_single_word_query(self):
        res = run(HEALTHCARE, "monitoring")["queries"]["monitoring"]
        self.assertEqual(res["matched_documents"], ["d2", "d9"])


class TestSimilarityMath(unittest.TestCase):

    def test_similarity_is_between_zero_and_one(self):
        res = run(HEALTHCARE, ["patient care", "medical research"])
        for query_res in res["queries"].values():
            for value in query_res["similarity"].values():
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0 + 1e-9)

    def test_query_vector_is_unit_length(self):
        res = run(HEALTHCARE, "medical research")["queries"]["medical research"]
        length = math.sqrt(sum(v["normalized"] ** 2
                               for v in res["query_vector"].values()))
        self.assertAlmostEqual(length, 1.0, places=9)

    def test_document_identical_to_query_has_similarity_one(self):
        res = run(HEALTHCARE, "patient care")["queries"]["patient care"]
        self.assertAlmostEqual(res["similarity"]["d1"], 1.0, places=9)

    def test_ranking_is_sorted_descending_with_ranks(self):
        res = run(HEALTHCARE, "patient care")["queries"]["patient care"]
        sims = [r["similarity"] for r in res["ranking"]]
        self.assertEqual(sims, sorted(sims, reverse=True))
        self.assertEqual([r["rank"] for r in res["ranking"]], [1, 2, 3])

    def test_repeated_query_term_uses_weighted_tf(self):
        docs = {"d1": "a b a", "d2": "c d", "d3": "a c"}
        res = run(docs, "a b a")["queries"]["a b a"]
        self.assertEqual(res["query_vector"]["a"]["query_tf"], 2)
        self.assertAlmostEqual(res["query_vector"]["a"]["weighted_tf"],
                               1 + math.log10(2))

    def test_ties_are_broken_by_document_number(self):
        docs = {"d1": "x y", "d2": "x y", "d3": "z w", "d10": "x y"}
        res = run(docs, "x y")["queries"]["x y"]
        self.assertEqual([r["doc_id"] for r in res["ranking"]],
                         ["d1", "d2", "d10"])


class TestFlexibility(unittest.TestCase):
    """The same function must work on a completely different dataset."""

    TECH = {
        "d1": "machine learning",
        "d2": "machine learning improves data processing",
        "d3": "data science tools support analysis",
        "d4": "artificial intelligence powers smart systems",
        "d5": "machine learning machine models support data science and "
              "machine learning",
        "d6": "cloud computing supports data storage",
        "d7": "artificial intelligence uses machine learning models",
        "d8": "data science explores data analytics through research "
              "computing systems",
        "d9": "cloud computing cloud storage supports data systems",
        "d10": "machine learning models improve machine learning "
               "applications research data systems",
    }

    def test_technology_dataset_matches_reference(self):
        res = run(self.TECH, ["machine learning", "data science"])["queries"]
        ml = res["machine learning"]
        self.assertEqual([r["doc_id"] for r in ml["ranking"]],
                         ["d1", "d5", "d10", "d2", "d7"])
        self.assertAlmostEqual(ml["similarity"]["d5"], 0.3809, places=4)
        ds = res["data science"]
        self.assertEqual([r["doc_id"] for r in ds["ranking"]],
                         ["d5", "d3", "d8"])

    def test_different_number_of_documents(self):
        docs = {"d1": "a b", "d2": "a b c", "d3": "c d",
                "d4": "e f", "d5": "a b"}
        res = run(docs, "a b")
        self.assertEqual(res["N"], 5)
        self.assertEqual(res["queries"]["a b"]["matched_documents"],
                         ["d1", "d2", "d5"])

    def test_single_query_string_is_accepted(self):
        res = run(HEALTHCARE, "patient care")
        self.assertEqual(list(res["queries"]), ["patient care"])

    def test_blank_queries_raise_error(self):
        with self.assertRaises(ValueError):
            run(HEALTHCARE, ["", "   "])


class TestFilesAndErrors(unittest.TestCase):

    def test_json_is_created_from_input_files(self):
        positional_index, tfidf_data = build_inputs(HEALTHCARE)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "pi.json").write_text(json.dumps(positional_index))
            (folder / "tf.json").write_text(json.dumps(tfidf_data))
            output = folder / "new_dir" / "similarity_ranking.json"

            with contextlib.redirect_stdout(io.StringIO()):
                results = run_similarity_ranking(
                    ["patient care", "medical research"],
                    tfidf_file=folder / "tf.json",
                    positional_index_file=folder / "pi.json",
                    output_file=output, show=False)

            self.assertTrue(output.exists())
            saved = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(saved, json.loads(json.dumps(results)))
            for key in ("matched_documents", "similarity", "ranking",
                        "query_vector", "query_length"):
                self.assertIn(key, saved["queries"]["patient care"])

    def test_show_true_prints_summary(self):
        positional_index, tfidf_data = build_inputs(HEALTHCARE)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            run_similarity_ranking(
                "patient care", tfidf_data=tfidf_data,
                positional_index=positional_index,
                output_file=None, show=True)
        text = buffer.getvalue()
        self.assertIn("Query vector length", text)
        self.assertIn("Ranking (highest similarity first): d1 > d5 > d6", text)

    def test_missing_input_files_give_clear_error(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                run_similarity_ranking(
                    "patient care",
                    tfidf_file=Path(folder) / "missing.json",
                    output_file=None, show=False)

    def test_invalid_tfidf_data_raises_key_error(self):
        positional_index, _ = build_inputs(HEALTHCARE)
        with self.assertRaises(KeyError):
            run_similarity_ranking(
                "patient care", tfidf_data={"N": 10},
                positional_index=positional_index,
                output_file=None, show=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)