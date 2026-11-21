import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SRC_FOLDER = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_FOLDER))

import tfidf_normalization as tn  # noqa: E402


def make_stats(raw_tf_by_term, idf_by_term, doc_ids):
    """Build a dictionary with the same structure as Member 2's output."""
    return {
        "N": len(doc_ids),
        "doc_ids": list(doc_ids),
        "terms": {
            term: {
                "df": sum(1 for v in raw_tf_by_term[term].values() if v > 0),
                "idf": idf_by_term[term],
                "raw_tf": raw_tf_by_term[term],
            }
            for term in raw_tf_by_term
        },
    }


def small_stats():
    """3 documents, 3 terms. d3 is an empty (all-zero) document."""
    docs = ["d1", "d2", "d3"]
    raw = {
        "a": {"d1": 1, "d2": 2, "d3": 0},
        "b": {"d1": 0, "d2": 10, "d3": 0},
        "c": {"d1": 3, "d2": 0, "d3": 0},
    }
    idf = {"a": 0.5, "b": 1.0, "c": 2.0}
    return make_stats(raw, idf, docs)


def healthcare_d1_stats():
    
    docs = [f"d{i}" for i in range(1, 11)]
    zeros = {d: 0 for d in docs}
    raw = {
        "patient": {**zeros, "d1": 1},
        "care": {**zeros, "d1": 1},
    }
    idf = {"patient": math.log10(10 / 9), "care": math.log10(10 / 4)}
    return make_stats(raw, idf, docs)


class TestWeightedTF(unittest.TestCase):

    def test_formula_for_several_frequencies(self):
        raw = {"t": {"d1": 1, "d2": 2, "d3": 3, "d4": 10}}
        stats = make_stats(raw, {"t": 1.0}, ["d1", "d2", "d3", "d4"])
        wtf = tn.calculate_weighted_tf(stats)["t"]

        self.assertAlmostEqual(wtf["d1"], 1.0)
        self.assertAlmostEqual(wtf["d2"], 1 + math.log10(2))
        self.assertAlmostEqual(wtf["d3"], 1.4771, places=4)
        self.assertAlmostEqual(wtf["d4"], 2.0)

    def test_zero_tf_gives_zero_weight(self):
        wtf = tn.calculate_weighted_tf(small_stats())
        self.assertEqual(wtf["a"]["d3"], 0.0)
        self.assertEqual(wtf["c"]["d2"], 0.0)

    def test_structure_matches_input(self):
        stats = small_stats()
        wtf = tn.calculate_weighted_tf(stats)
        self.assertEqual(set(wtf), set(stats["terms"]))
        for term in wtf:
            self.assertEqual(set(wtf[term]), set(stats["doc_ids"]))

    def test_does_not_modify_input(self):
        stats = small_stats()
        before = json.dumps(stats, sort_keys=True)
        tn.calculate_weighted_tf(stats)
        self.assertEqual(json.dumps(stats, sort_keys=True), before)

    def test_invalid_stats_raise_errors(self):
        with self.assertRaises(TypeError):
            tn.calculate_weighted_tf([])
        with self.assertRaises(KeyError):
            tn.calculate_weighted_tf({"N": 1, "doc_ids": ["d1"]})
        with self.assertRaises(ValueError):
            tn.calculate_weighted_tf({"N": 0, "doc_ids": [], "terms": {}})
        with self.assertRaises(ValueError):
            tn.calculate_weighted_tf({"N": 1, "doc_ids": ["d1"], "terms": {}})
        with self.assertRaises(KeyError):
            tn.calculate_weighted_tf(
                {"N": 1, "doc_ids": ["d1"], "terms": {"t": {"raw_tf": {}}}})


class TestTFIDF(unittest.TestCase):

    def setUp(self):
        self.stats = small_stats()
        self.wtf = tn.calculate_weighted_tf(self.stats)
        self.tfidf = tn.calculate_tfidf(self.stats, self.wtf)

    def test_tfidf_is_weighted_tf_times_idf(self):
        self.assertAlmostEqual(self.tfidf["a"]["d1"], 1.0 * 0.5)
        self.assertAlmostEqual(self.tfidf["a"]["d2"], (1 + math.log10(2)) * 0.5)
        self.assertAlmostEqual(self.tfidf["b"]["d2"], 2.0 * 1.0)
        self.assertAlmostEqual(self.tfidf["c"]["d1"],
                               (1 + math.log10(3)) * 2.0)

    def test_zero_weight_stays_zero(self):
        self.assertEqual(self.tfidf["b"]["d1"], 0.0)
        self.assertEqual(self.tfidf["c"]["d3"], 0.0)

    def test_uses_idf_from_member2_without_recalculating(self):
        # IDF 0.5 is not log10(N/DF) for these numbers; it must be used as is.
        stats = small_stats()
        stats["terms"]["a"]["idf"] = 123.0
        wtf = tn.calculate_weighted_tf(stats)
        tfidf = tn.calculate_tfidf(stats, wtf)
        self.assertAlmostEqual(tfidf["a"]["d1"], 123.0)

    def test_empty_weighted_tf_raises(self):
        with self.assertRaises(ValueError):
            tn.calculate_tfidf(self.stats, {})

    def test_unknown_term_raises(self):
        with self.assertRaises(KeyError):
            tn.calculate_tfidf(self.stats, {"ghost": {"d1": 1.0}})


class TestL2Norms(unittest.TestCase):

    def test_known_3_4_5_vector(self):
        tfidf = {"x": {"d1": 3.0}, "y": {"d1": 4.0}}
        self.assertAlmostEqual(tn.calculate_l2_norms(tfidf)["d1"], 5.0)

    def test_each_document_is_independent(self):
        tfidf = {
            "x": {"d1": 3.0, "d2": 1.0},
            "y": {"d1": 4.0, "d2": 0.0},
        }
        norms = tn.calculate_l2_norms(tfidf)
        self.assertAlmostEqual(norms["d1"], 5.0)
        self.assertAlmostEqual(norms["d2"], 1.0)

    def test_zero_document_has_zero_norm(self):
        stats = small_stats()
        tfidf = tn.calculate_tfidf(stats, tn.calculate_weighted_tf(stats))
        self.assertEqual(tn.calculate_l2_norms(tfidf)["d3"], 0.0)

    def test_norm_matches_sqrt_of_sum_of_squares(self):
        stats = small_stats()
        tfidf = tn.calculate_tfidf(stats, tn.calculate_weighted_tf(stats))
        expected_d2 = math.sqrt(sum(tfidf[t]["d2"] ** 2 for t in tfidf))
        self.assertAlmostEqual(tn.calculate_l2_norms(tfidf)["d2"], expected_d2)

    def test_returns_all_documents(self):
        stats = small_stats()
        tfidf = tn.calculate_tfidf(stats, tn.calculate_weighted_tf(stats))
        self.assertEqual(list(tn.calculate_l2_norms(tfidf)), stats["doc_ids"])

    def test_empty_matrix_raises(self):
        with self.assertRaises(ValueError):
            tn.calculate_l2_norms({})


class TestNormalization(unittest.TestCase):

    def setUp(self):
        self.stats = small_stats()
        self.tfidf = tn.calculate_tfidf(
            self.stats, tn.calculate_weighted_tf(self.stats))
        self.norms = tn.calculate_l2_norms(self.tfidf)
        self.normalized = tn.normalize_tfidf(self.tfidf, self.norms)

    def test_non_zero_documents_have_length_one(self):
        for doc_id in ("d1", "d2"):
            length = math.sqrt(
                sum(self.normalized[t][doc_id] ** 2 for t in self.normalized))
            self.assertAlmostEqual(length, 1.0, places=9)

    def test_weight_equals_tfidf_divided_by_norm(self):
        self.assertAlmostEqual(
            self.normalized["a"]["d2"],
            self.tfidf["a"]["d2"] / self.norms["d2"])

    def test_zero_norm_document_gives_all_zeros(self):
        for term in self.normalized:
            self.assertEqual(self.normalized[term]["d3"], 0.0)

    def test_all_normalized_weights_between_zero_and_one(self):
        for row in self.normalized.values():
            for value in row.values():
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0 + 1e-12)

    def test_single_term_document_normalizes_to_one(self):
        out = tn.normalize_tfidf({"x": {"d1": 0.7}}, {"d1": 0.7})
        self.assertAlmostEqual(out["x"]["d1"], 1.0)

    def test_empty_inputs_raise(self):
        with self.assertRaises(ValueError):
            tn.normalize_tfidf({}, {"d1": 1.0})
        with self.assertRaises(ValueError):
            tn.normalize_tfidf({"x": {"d1": 1.0}}, {})



class TestHealthcareReference(unittest.TestCase):

    def test_d1_reference_numbers(self):
        stats = healthcare_d1_stats()
        wtf = tn.calculate_weighted_tf(stats)
        tfidf = tn.calculate_tfidf(stats, wtf)
        norms = tn.calculate_l2_norms(tfidf)
        normalized = tn.normalize_tfidf(tfidf, norms)

        self.assertAlmostEqual(tfidf["patient"]["d1"], 0.0458, places=4)
        self.assertAlmostEqual(tfidf["care"]["d1"], 0.3979, places=4)
        self.assertAlmostEqual(norms["d1"], 0.4006, places=4)
        self.assertAlmostEqual(normalized["patient"]["d1"], 0.1142, places=4)
        self.assertAlmostEqual(normalized["care"]["d1"], 0.9935, places=4)
        self.assertEqual(norms["d2"], 0.0)



class TestPipeline(unittest.TestCase):

    def run_pipeline(self, stats, output_file):
        with mock.patch.object(tn, "run_term_statistics", return_value=stats), \
             mock.patch.object(tn, "OUTPUT_FILE", output_file), \
             contextlib.redirect_stdout(io.StringIO()):
            return tn.run_tfidf_normalization(show=False)

    def test_results_have_required_keys(self):
        with tempfile.TemporaryDirectory() as folder:
            results = self.run_pipeline(
                small_stats(), Path(folder) / "outputs" / "result.json")
        for key in ("N", "doc_ids", "raw_tf", "weighted_tf", "idf",
                    "tfidf", "l2_norms", "normalized_tfidf"):
            self.assertIn(key, results)
        self.assertEqual(results["N"], 3)
        self.assertEqual(results["doc_ids"], ["d1", "d2", "d3"])

    def test_json_file_is_created_and_matches_results(self):
        with tempfile.TemporaryDirectory() as folder:
            output_file = Path(folder) / "outputs" / "result.json"
            self.assertFalse(output_file.parent.exists())   # folder is created

            results = self.run_pipeline(small_stats(), output_file)

            self.assertTrue(output_file.exists())
            with open(output_file, encoding="utf-8") as file:
                saved = json.load(file)
        self.assertEqual(saved, json.loads(json.dumps(results)))

    def test_show_true_prints_summary(self):
        with tempfile.TemporaryDirectory() as folder:
            buffer = io.StringIO()
            with mock.patch.object(tn, "run_term_statistics",
                                   return_value=small_stats()), \
                 mock.patch.object(tn, "OUTPUT_FILE",
                                   Path(folder) / "r.json"), \
                 contextlib.redirect_stdout(buffer):
                tn.run_tfidf_normalization(show=True)
        text = buffer.getvalue()
        self.assertIn("Normalized TF-IDF Matrix", text)
        self.assertIn("L2 Norm", text)

    def test_missing_positional_index_gives_clear_error(self):
        error = FileNotFoundError("Positional index not found")
        with mock.patch.object(tn, "run_term_statistics", side_effect=error):
            with self.assertRaises(FileNotFoundError) as context:
                tn.run_tfidf_normalization(show=False)
        self.assertIn("positional_index.json", str(context.exception))

    def test_empty_statistics_raise_value_error(self):
        empty = {"N": 0, "doc_ids": [], "terms": {}}
        with mock.patch.object(tn, "run_term_statistics", return_value=empty):
            with self.assertRaises(ValueError):
                tn.run_tfidf_normalization(show=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
