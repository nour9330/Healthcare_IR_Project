
import ast
import contextlib
import copy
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


def build_member2_output(documents):
    
    doc_ids = list(documents)
    n_docs = len(doc_ids)

    counts = {doc_id: {} for doc_id in doc_ids}
    for doc_id, text in documents.items():
        for token in text.lower().split():
            counts[doc_id][token] = counts[doc_id].get(token, 0) + 1

    vocabulary = sorted({t for c in counts.values() for t in c})

    terms = {}
    for term in vocabulary:
        raw_tf = {d: counts[d].get(term, 0) for d in doc_ids}
        df = sum(1 for value in raw_tf.values() if value > 0)
        terms[term] = {"df": df, "idf": math.log10(n_docs / df),
                       "raw_tf": raw_tf}

    return {"N": n_docs, "doc_ids": doc_ids, "terms": terms}


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file)
    return path


def quiet(function, *args, **kwargs):
    """Call function with printing suppressed."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


# Small dataset with non-"dN" ids and an empty document.
#   N = 4;  DF(x)=1, DF(y)=2, DF(z)=2
SMALL_DOCS = {
    "doc_a": "x y y",
    "doc_b": "y z",
    "doc_c": "z z z z z z z z z z",      # z occurs 10 times
    "doc_empty": "",
}

# The ten Healthcare documents (d1.txt ... d10.txt).
HEALTHCARE_DOCS = {
    "d1": "patient care",
    "d2": "patient safety needs careful monitoring",
    "d3": "medical research improves treatment",
    "d4": "medical treatment supports patient recovery",
    "d5": "patient care patient safety medical research patient care",
    "d6": "hospital staff provide patient care",
    "d7": "clinical teams support patient recovery through treatment",
    "d8": "medical research uses patient records and clinical data",
    "d9": "patient monitoring patient monitoring supports care",
    "d10": ("health information systems improve patient safety "
            "medical records clinical services"),
}

# Reference values from the project PDF (Healthcare version).
HEALTHCARE_L2 = {
    "d1": 0.4006, "d2": 1.6625, "d3": 1.2796, "d4": 1.1590, "d5": 0.9540,
    "d6": 1.7778, "d7": 2.0093, "d8": 2.0318, "d9": 1.2155, "d10": 2.4755,
}


def run_pipeline_functions(stats):
    """Run the four calculation functions in order (no files)."""
    weighted = tn.calculate_weighted_tf(stats)
    tfidf = tn.calculate_tfidf(stats, weighted)
    norms = tn.calculate_l2_norms(tfidf)
    normalized = tn.normalize_tfidf(tfidf, norms)
    return weighted, tfidf, norms, normalized


class TestFixtureConsistency(unittest.TestCase):

    def check_consistent(self, stats):
        for term, data in stats["terms"].items():
            df = sum(1 for v in data["raw_tf"].values() if v > 0)
            self.assertEqual(data["df"], df, term)
            self.assertAlmostEqual(
                data["idf"], math.log10(stats["N"] / df), places=12,
                msg=term)

    def test_small_fixture_is_consistent(self):
        stats = build_member2_output(SMALL_DOCS)
        self.check_consistent(stats)
        self.assertEqual(stats["terms"]["x"]["df"], 1)
        self.assertAlmostEqual(stats["terms"]["x"]["idf"], math.log10(4))
        self.assertEqual(stats["terms"]["y"]["df"], 2)
        self.assertAlmostEqual(stats["terms"]["y"]["idf"], math.log10(2))

    def test_healthcare_fixture_matches_pdf_df_and_idf(self):
        stats = build_member2_output(HEALTHCARE_DOCS)
        self.check_consistent(stats)
        self.assertEqual(stats["N"], 10)
        self.assertEqual(len(stats["terms"]), 28)
        for term, df, idf in [("patient", 9, 0.0458), ("care", 4, 0.3979),
                              ("medical", 5, 0.3010), ("hospital", 1, 1.0),
                              ("monitoring", 2, 0.6990)]:
            self.assertEqual(stats["terms"][term]["df"], df, term)
            self.assertAlmostEqual(stats["terms"][term]["idf"], idf,
                                   places=4, msg=term)



class TestWeightedTF(unittest.TestCase):

    def setUp(self):
        self.stats = build_member2_output(SMALL_DOCS)
        self.wtf = tn.calculate_weighted_tf(self.stats)

    def test_formula(self):
        self.assertAlmostEqual(self.wtf["x"]["doc_a"], 1.0)            # tf 1
        self.assertAlmostEqual(self.wtf["y"]["doc_a"],
                               1 + math.log10(2))                      # tf 2
        self.assertAlmostEqual(self.wtf["z"]["doc_c"], 2.0)            # tf 10

    def test_healthcare_values_from_pdf(self):
        stats = build_member2_output(HEALTHCARE_DOCS)
        wtf = tn.calculate_weighted_tf(stats)
        self.assertAlmostEqual(wtf["patient"]["d5"], 1.4771, places=4)  # tf 3
        self.assertAlmostEqual(wtf["care"]["d5"], 1.3010, places=4)     # tf 2
        self.assertAlmostEqual(wtf["monitoring"]["d9"], 1.3010, places=4)

    def test_zero_tf_gives_zero_weight(self):
        self.assertEqual(self.wtf["x"]["doc_b"], 0.0)
        self.assertEqual(self.wtf["z"]["doc_empty"], 0.0)

    def test_dimensions_come_from_the_input(self):
        self.assertEqual(set(self.wtf), set(self.stats["terms"]))
        for term in self.wtf:
            self.assertEqual(list(self.wtf[term]), self.stats["doc_ids"])

    def test_does_not_modify_input(self):
        before = copy.deepcopy(self.stats)
        tn.calculate_weighted_tf(self.stats)
        self.assertEqual(self.stats, before)



class TestTFIDF(unittest.TestCase):

    def setUp(self):
        self.stats = build_member2_output(SMALL_DOCS)
        wtf = tn.calculate_weighted_tf(self.stats)
        self.tfidf = tn.calculate_tfidf(self.stats, wtf)

    def test_tfidf_is_weighted_tf_times_idf(self):
        # x: df=1 -> idf=log10(4);  y: df=2 -> idf=log10(2);  z: df=2
        self.assertAlmostEqual(self.tfidf["x"]["doc_a"], 1.0 * math.log10(4))
        self.assertAlmostEqual(self.tfidf["y"]["doc_a"],
                               (1 + math.log10(2)) * math.log10(2))
        self.assertAlmostEqual(self.tfidf["y"]["doc_b"], 1.0 * math.log10(2))
        self.assertAlmostEqual(self.tfidf["z"]["doc_c"], 2.0 * math.log10(2))

    def test_zero_weight_stays_zero(self):
        self.assertEqual(self.tfidf["x"]["doc_b"], 0.0)
        self.assertEqual(self.tfidf["z"]["doc_empty"], 0.0)

    def test_uses_idf_from_member2_without_recalculating(self):
        # Deliberately inconsistent IDF: if Member 3 recomputed IDF from
        # DF and N, the result would not be 123.
        stats = copy.deepcopy(self.stats)
        stats["terms"]["x"]["idf"] = 123.0
        wtf = tn.calculate_weighted_tf(stats)
        tfidf = tn.calculate_tfidf(stats, wtf)
        self.assertAlmostEqual(tfidf["x"]["doc_a"], 123.0)

    def test_healthcare_values_from_pdf(self):
        stats = build_member2_output(HEALTHCARE_DOCS)
        tfidf = tn.calculate_tfidf(stats, tn.calculate_weighted_tf(stats))
        self.assertAlmostEqual(tfidf["care"]["d5"], 0.5177, places=4)
        self.assertAlmostEqual(tfidf["patient"]["d5"], 0.0676, places=4)
        self.assertAlmostEqual(tfidf["monitoring"]["d9"], 0.9094, places=4)

    def test_empty_weighted_tf_raises(self):
        with self.assertRaises(ValueError):
            tn.calculate_tfidf(self.stats, {})

    def test_unknown_term_raises(self):
        with self.assertRaises(KeyError):
            tn.calculate_tfidf(self.stats, {"ghost": {"doc_a": 1.0}})



class TestL2Norms(unittest.TestCase):

    def test_known_3_4_5_vector(self):
        tfidf = {"p": {"u": 3.0}, "q": {"u": 4.0}}
        self.assertAlmostEqual(tn.calculate_l2_norms(tfidf)["u"], 5.0)

    def test_each_document_is_independent(self):
        tfidf = {"p": {"u": 3.0, "v": 1.0}, "q": {"u": 4.0, "v": 0.0}}
        norms = tn.calculate_l2_norms(tfidf)
        self.assertAlmostEqual(norms["u"], 5.0)
        self.assertAlmostEqual(norms["v"], 1.0)

    def test_hand_computed_small_dataset(self):
        stats = build_member2_output(SMALL_DOCS)
        _, _, norms, _ = run_pipeline_functions(stats)
        idf2 = math.log10(2)
        # doc_b = (y: 1*idf2, z: 1*idf2) -> sqrt(2) * idf2
        self.assertAlmostEqual(norms["doc_b"], math.sqrt(2) * idf2)
        # doc_c = (z: 2*idf2)
        self.assertAlmostEqual(norms["doc_c"], 2 * idf2)
        # empty document has no terms
        self.assertEqual(norms["doc_empty"], 0.0)

    def test_healthcare_lengths_from_pdf(self):
        stats = build_member2_output(HEALTHCARE_DOCS)
        _, _, norms, _ = run_pipeline_functions(stats)
        for doc_id, expected in HEALTHCARE_L2.items():
            self.assertAlmostEqual(norms[doc_id], expected, places=4,
                                   msg=doc_id)

    def test_returns_all_documents_in_order(self):
        stats = build_member2_output(SMALL_DOCS)
        _, _, norms, _ = run_pipeline_functions(stats)
        self.assertEqual(list(norms), stats["doc_ids"])

    def test_empty_matrix_raises(self):
        with self.assertRaises(ValueError):
            tn.calculate_l2_norms({})

    def test_rows_with_different_documents_raise(self):
        with self.assertRaises(ValueError):
            tn.calculate_l2_norms({"p": {"u": 1.0, "v": 1.0},
                                   "q": {"u": 1.0}})



class TestNormalization(unittest.TestCase):

    def setUp(self):
        self.stats = build_member2_output(SMALL_DOCS)
        _, self.tfidf, self.norms, self.normalized = \
            run_pipeline_functions(self.stats)

    def length(self, doc_id):
        return math.sqrt(sum(self.normalized[t][doc_id] ** 2
                             for t in self.normalized))

    def test_non_zero_documents_have_length_one(self):
        for doc_id in ("doc_a", "doc_b", "doc_c"):
            self.assertAlmostEqual(self.length(doc_id), 1.0, places=12)

    def test_hand_computed_values(self):
        # doc_c has a single term -> its weight normalizes to exactly 1
        self.assertAlmostEqual(self.normalized["z"]["doc_c"], 1.0)
        # doc_b has two equal weights -> each is 1/sqrt(2)
        self.assertAlmostEqual(self.normalized["y"]["doc_b"],
                               1 / math.sqrt(2))
        self.assertAlmostEqual(self.normalized["z"]["doc_b"],
                               1 / math.sqrt(2))

    def test_zero_norm_document_gives_all_zeros(self):
        for term in self.normalized:
            self.assertEqual(self.normalized[term]["doc_empty"], 0.0)

    def test_all_weights_between_zero_and_one(self):
        for row in self.normalized.values():
            for value in row.values():
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0 + 1e-12)

    def test_healthcare_values_from_pdf(self):
        stats = build_member2_output(HEALTHCARE_DOCS)
        _, _, _, normalized = run_pipeline_functions(stats)
        for term, doc_id, expected in [
                ("care", "d1", 0.9935), ("patient", "d1", 0.1142),
                ("care", "d5", 0.5427), ("monitoring", "d9", 0.7482),
                ("supports", "d4", 0.6031), ("research", "d5", 0.5481),
                ("medical", "d10", 0.1216), ("patient", "d5", 0.0709)]:
            self.assertAlmostEqual(normalized[term][doc_id], expected,
                                   places=4, msg=f"{term}/{doc_id}")
        for doc_id in HEALTHCARE_DOCS:
            length = math.sqrt(sum(normalized[t][doc_id] ** 2
                                   for t in normalized))
            self.assertAlmostEqual(length, 1.0, places=9, msg=doc_id)

    def test_term_in_every_document_gives_zero_vectors(self):
        # IDF = log10(N/N) = 0 for every term -> all norms 0, no crash.
        stats = build_member2_output({"p": "x y", "q": "x y"})
        _, _, norms, normalized = run_pipeline_functions(stats)
        self.assertEqual(norms, {"p": 0.0, "q": 0.0})
        for row in normalized.values():
            self.assertEqual(row, {"p": 0.0, "q": 0.0})

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            tn.normalize_tfidf({}, {"u": 1.0})
        with self.assertRaises(ValueError):
            tn.normalize_tfidf({"p": {"u": 1.0}}, {})
        with self.assertRaises(ValueError):
            tn.normalize_tfidf({"p": {"u": 1.0, "v": 1.0}}, {"u": 1.0})



class TestValidation(unittest.TestCase):

    def valid(self):
        return build_member2_output(SMALL_DOCS)

    def test_valid_stats_pass(self):
        tn._validate_stats(self.valid())

    def test_wrong_type(self):
        with self.assertRaises(TypeError):
            tn._validate_stats([])

    def test_missing_top_level_keys(self):
        for key in ("N", "doc_ids", "terms"):
            stats = self.valid()
            del stats[key]
            with self.assertRaises(KeyError, msg=key):
                tn._validate_stats(stats)

    def test_no_documents_or_no_terms(self):
        with self.assertRaises(ValueError):
            tn._validate_stats({"N": 0, "doc_ids": [], "terms": {}})
        with self.assertRaises(ValueError):
            tn._validate_stats({"N": 1, "doc_ids": ["d1"], "terms": {}})

    def test_n_must_match_doc_ids(self):
        stats = self.valid()
        stats["N"] = 99
        with self.assertRaises(ValueError):
            tn._validate_stats(stats)

    def test_duplicate_doc_ids(self):
        stats = self.valid()
        stats["doc_ids"] = ["doc_a", "doc_a", "doc_c", "doc_empty"]
        with self.assertRaises(ValueError):
            tn._validate_stats(stats)

    def test_term_missing_idf_or_raw_tf(self):
        for key in ("idf", "raw_tf"):
            stats = self.valid()
            del stats["terms"]["x"][key]
            with self.assertRaises(KeyError, msg=key):
                tn._validate_stats(stats)

    def test_raw_tf_must_cover_exactly_the_documents(self):
        stats = self.valid()
        del stats["terms"]["x"]["raw_tf"]["doc_b"]
        with self.assertRaises(ValueError):
            tn._validate_stats(stats)
        stats = self.valid()
        stats["terms"]["x"]["raw_tf"]["doc_zzz"] = 1
        with self.assertRaises(ValueError):
            tn._validate_stats(stats)

    def test_bad_numbers(self):
        for path, bad in [("idf", -1.0), ("idf", "high"), ("idf", None),
                          ("idf", float("nan"))]:
            stats = self.valid()
            stats["terms"]["x"][path] = bad
            with self.assertRaises(ValueError, msg=repr(bad)):
                tn._validate_stats(stats)
        for bad in (-1, "2", None, True):
            stats = self.valid()
            stats["terms"]["x"]["raw_tf"]["doc_a"] = bad
            with self.assertRaises(ValueError, msg=repr(bad)):
                tn._validate_stats(stats)

    def test_calculation_functions_validate_their_input(self):
        with self.assertRaises(TypeError):
            tn.calculate_weighted_tf([])
        with self.assertRaises(ValueError):
            tn.calculate_weighted_tf({"N": 0, "doc_ids": [], "terms": {}})


class TestLoadingMember2Json(unittest.TestCase):

    def test_loads_valid_file(self):
        stats = build_member2_output(SMALL_DOCS)
        with tempfile.TemporaryDirectory() as folder:
            path = write_json(Path(folder) / "term_statistics.json", stats)
            self.assertEqual(tn.load_term_statistics_file(path), stats)

    def test_missing_file_gives_clear_error(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError) as context:
                tn.load_term_statistics_file(Path(folder) / "nope.json")
        self.assertIn("term_statistics", str(context.exception))

    def test_invalid_json_gives_clear_error(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "term_statistics.json"
            path.write_text('{"N": 10, "doc_ids": [', encoding="utf-8")
            with self.assertRaises(ValueError) as context:
                tn.load_term_statistics_file(path)
        self.assertIn("Invalid JSON", str(context.exception))

    def test_empty_file_gives_clear_error(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "term_statistics.json"
            path.write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                tn.load_term_statistics_file(path)

    def test_directory_instead_of_file(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                tn.load_term_statistics_file(folder)

    def test_non_utf8_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "term_statistics.json"
            path.write_bytes(b"\xff\xfe\x00{")
            with self.assertRaises(ValueError):
                tn.load_term_statistics_file(path)

    def test_implementation_does_not_import_member2_code(self):
        source = Path(tn.__file__).read_text(encoding="utf-8")
        imported = set()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module)
        self.assertNotIn("term_statistics", imported)
        self.assertNotIn("run_term_statistics", dir(tn))



class TestPipeline(unittest.TestCase):

    def run_with_files(self, stats, show=False):
        """Write stats to a temp input file, run the pipeline, return
        (results, saved_json, output_path_existed_before)."""
        with tempfile.TemporaryDirectory() as folder:
            input_file = write_json(Path(folder) / "in" / "stats.json", stats)
            output_file = Path(folder) / "new_outputs" / "result.json"
            existed = output_file.parent.exists()
            results = quiet(tn.run_tfidf_normalization, show=show,
                            input_file=input_file, output_file=output_file)
            with open(output_file, encoding="utf-8") as file:
                saved = json.load(file)
        return results, saved, existed

    def test_results_have_required_keys_and_dimensions(self):
        stats = build_member2_output(SMALL_DOCS)
        results, _, _ = self.run_with_files(stats)
        for key in ("N", "doc_ids", "raw_tf", "weighted_tf", "idf",
                    "tfidf", "l2_norms", "normalized_tfidf"):
            self.assertIn(key, results)
        self.assertEqual(results["N"], 4)
        self.assertEqual(results["doc_ids"], list(SMALL_DOCS))
        self.assertEqual(set(results["idf"]), set(stats["terms"]))
        self.assertEqual(list(results["l2_norms"]), results["doc_ids"])

    def test_json_file_created_in_new_folder_and_matches_results(self):
        stats = build_member2_output(SMALL_DOCS)
        results, saved, existed = self.run_with_files(stats)
        self.assertFalse(existed)                # outputs folder was created
        self.assertEqual(saved, json.loads(json.dumps(results)))

    def test_default_paths_are_read_at_call_time(self):
        stats = build_member2_output(SMALL_DOCS)
        with tempfile.TemporaryDirectory() as folder:
            input_file = write_json(Path(folder) / "term_statistics.json",
                                    stats)
            output_file = Path(folder) / "tfidf_normalized.json"
            with mock.patch.object(tn, "INPUT_FILE", input_file), \
                 mock.patch.object(tn, "OUTPUT_FILE", output_file):
                quiet(tn.run_tfidf_normalization, show=False)
            self.assertTrue(output_file.exists())
            

    def test_show_true_prints_summary(self):
        stats = build_member2_output(SMALL_DOCS)
        with tempfile.TemporaryDirectory() as folder:
            input_file = write_json(Path(folder) / "s.json", stats)
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                tn.run_tfidf_normalization(
                    show=True, input_file=input_file,
                    output_file=Path(folder) / "r.json")
        text = buffer.getvalue()
        self.assertIn("Normalized TF-IDF Matrix", text)
        self.assertIn("L2 Norm", text)
        self.assertIn("doc_empty", text)

    def test_missing_input_file(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                tn.run_tfidf_normalization(
                    show=False, input_file=Path(folder) / "missing.json",
                    output_file=Path(folder) / "out.json")
            self.assertFalse((Path(folder) / "out.json").exists())

    def test_invalid_content_raises_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            bad = write_json(Path(folder) / "bad.json", {"N": 3})
            with self.assertRaises(KeyError):
                tn.run_tfidf_normalization(
                    show=False, input_file=bad,
                    output_file=Path(folder) / "out.json")
            not_a_dict = write_json(Path(folder) / "list.json", [1, 2])
            with self.assertRaises(TypeError):
                tn.run_tfidf_normalization(
                    show=False, input_file=not_a_dict,
                    output_file=Path(folder) / "out.json")
            self.assertFalse((Path(folder) / "out.json").exists())

    def test_empty_statistics_raise_value_error(self):
        with tempfile.TemporaryDirectory() as folder:
            empty = write_json(Path(folder) / "e.json",
                               {"N": 0, "doc_ids": [], "terms": {}})
            with self.assertRaises(ValueError):
                tn.run_tfidf_normalization(show=False, input_file=empty,
                                           output_file=Path(folder) / "o.json")



class TestDatasetIndependence(unittest.TestCase):

    def run_dataset(self, documents):
        stats = build_member2_output(documents)
        with tempfile.TemporaryDirectory() as folder:
            input_file = write_json(Path(folder) / "s.json", stats)
            return quiet(tn.run_tfidf_normalization, show=False,
                         input_file=input_file,
                         output_file=Path(folder) / "o.json")

    def test_arbitrary_document_ids_and_order(self):
        docs = {"zeta": "red green", "alpha": "green blue blue",
                "Mid-3": "red red red blue"}
        results = self.run_dataset(docs)
        self.assertEqual(results["doc_ids"], ["zeta", "alpha", "Mid-3"])
        self.assertEqual(results["N"], 3)
        for doc_id in docs:
            self.assertIn(doc_id, results["l2_norms"])

    def test_single_document_collection(self):
        # N = 1 -> every IDF is log10(1/1) = 0 -> zero vector, no crash.
        results = self.run_dataset({"only": "a b c"})
        self.assertEqual(results["N"], 1)
        self.assertEqual(results["l2_norms"], {"only": 0.0})

    def test_larger_collection_with_larger_vocabulary(self):
        docs = {
            f"file_{i:03d}": " ".join(f"w{(i * j) % 17}"
                                       for j in range(1, 6 + i % 4))
            for i in range(1, 41)
        }
        results = self.run_dataset(docs)
        self.assertEqual(results["N"], 40)
        self.assertEqual(len(results["doc_ids"]), 40)
        n_terms = len(results["idf"])
        self.assertGreater(n_terms, 10)
        self.assertEqual(len(results["normalized_tfidf"]), n_terms)
        for doc_id in results["doc_ids"]:
            norm = results["l2_norms"][doc_id]
            length = math.sqrt(sum(row[doc_id] ** 2
                               for row in results["normalized_tfidf"].values()))
            if norm > 0:
                self.assertAlmostEqual(length, 1.0, places=9, msg=doc_id)
            else:
                self.assertEqual(length, 0.0)

    def test_display_handles_long_document_ids(self):
        results = self.run_dataset({"a_very_long_document_name_001": "p q",
                                    "a_very_long_document_name_002": "q r"})
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            tn.display_results(results)
        text = buffer.getvalue()
        self.assertIn("a_very_long_document_name_001", text)
        self.assertIn("a_very_long_document_name_002", text)

    def test_unicode_terms_survive_save_and_load(self):
        stats = build_member2_output({"d1": "café naïve", "d2": "café"})
        with tempfile.TemporaryDirectory() as folder:
            input_file = write_json(Path(folder) / "s.json", stats)
            output_file = Path(folder) / "o.json"
            quiet(tn.run_tfidf_normalization, show=False,
                  input_file=input_file, output_file=output_file)
            saved = json.loads(output_file.read_text(encoding="utf-8"))
        self.assertIn("naïve", saved["normalized_tfidf"])



class TestOutputUsableByMember5(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        stats = build_member2_output(HEALTHCARE_DOCS)
        cls.folder = tempfile.TemporaryDirectory()
        input_file = write_json(Path(cls.folder.name) / "s.json", stats)
        output_file = Path(cls.folder.name) / "o.json"
        quiet(tn.run_tfidf_normalization, show=False,
              input_file=input_file, output_file=output_file)
        with open(output_file, encoding="utf-8") as file:
            cls.data = json.load(file)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def similarity(self, query_terms, doc_id):
        weights = {t: (1 + math.log10(query_terms.count(t))) * self.data["idf"][t]
                   for t in set(query_terms)}
        length = math.sqrt(sum(w * w for w in weights.values()))
        return sum((w / length) * self.data["normalized_tfidf"][t][doc_id]
                   for t, w in weights.items())

    def test_structure(self):
        norm = self.data["normalized_tfidf"]
        self.assertEqual(set(norm), set(self.data["idf"]))
        for term, row in norm.items():
            self.assertEqual(list(row), self.data["doc_ids"], term)

    def test_patient_care_similarity_from_pdf(self):
        query = ["patient", "care"]
        for doc_id, expected in [("d1", 1.0), ("d5", 0.5473), ("d6", 0.2253)]:
            self.assertAlmostEqual(self.similarity(query, doc_id), expected,
                                   places=4, msg=doc_id)

    def test_medical_research_similarity_from_pdf(self):
        query = ["medical", "research"]
        for doc_id, expected in [("d3", 0.4715), ("d5", 0.6325),
                                 ("d8", 0.2970)]:
            self.assertAlmostEqual(self.similarity(query, doc_id), expected,
                                   places=4, msg=doc_id)

    def test_boolean_and_query_similarity_from_pdf(self):
        query = ["patient", "care", "medical", "research"]
        self.assertAlmostEqual(self.similarity(query, "d5"), 0.8296, places=4)



BAD_NON_NEGATIVE_NUMBERS = [-0.5, -1, float("nan"), float("inf"),
                            float("-inf"), "1", None, True, False, [1]]


class TestRawTfMustBeNonNegativeInteger(unittest.TestCase):

    def valid(self):
        return build_member2_output(SMALL_DOCS)

    def test_integers_are_accepted(self):
        stats = self.valid()
        tn._validate_stats(stats)                               # normal case
        stats["terms"]["x"]["raw_tf"]["doc_a"] = 0              # zero
        stats["terms"]["y"]["raw_tf"]["doc_a"] = 10 ** 12       # very large
        tn._validate_stats(stats)

    def test_non_integer_values_are_rejected(self):
        bad_values = [1.5, 2.0, 0.0, -1, -0.5, float("nan"), float("inf"),
                      "2", None, True, False, [1]]
        for bad in bad_values:
            stats = self.valid()
            stats["terms"]["x"]["raw_tf"]["doc_a"] = bad
            with self.assertRaises(ValueError, msg=repr(bad)):
                tn._validate_stats(stats)

    def test_error_message_names_term_document_and_rule(self):
        stats = self.valid()
        stats["terms"]["y"]["raw_tf"]["doc_b"] = 1.5
        with self.assertRaises(ValueError) as context:
            tn._validate_stats(stats)
        message = str(context.exception)
        for fragment in ("y", "doc_b", "1.5", "integer"):
            self.assertIn(fragment, message)

    def test_every_calculation_entry_point_rejects_float_tf(self):
        stats = self.valid()
        stats["terms"]["x"]["raw_tf"]["doc_a"] = 1.5
        with self.assertRaises(ValueError):
            tn.calculate_weighted_tf(stats)

    def test_pipeline_rejects_float_tf_and_writes_nothing(self):
        stats = self.valid()
        stats["terms"]["x"]["raw_tf"]["doc_a"] = 1.5
        with tempfile.TemporaryDirectory() as folder:
            input_file = write_json(Path(folder) / "s.json", stats)
            output_file = Path(folder) / "o.json"
            with self.assertRaises(ValueError):
                tn.run_tfidf_normalization(show=False, input_file=input_file,
                                           output_file=output_file)
            self.assertFalse(output_file.exists())

    def test_integers_survive_json_round_trip(self):
        # json.dump/json.load must keep ints as ints (Member 2 writes ints)
        stats = self.valid()
        with tempfile.TemporaryDirectory() as folder:
            path = write_json(Path(folder) / "s.json", stats)
            loaded = tn.load_term_statistics_file(path)
        tn._validate_stats(loaded)
 
 
class TestCalculateTfidfInputValidation(unittest.TestCase):

    def setUp(self):
        self.stats = build_member2_output(SMALL_DOCS)
        self.wtf = tn.calculate_weighted_tf(self.stats)

    def test_exact_weighted_tf_is_accepted(self):
        tfidf = tn.calculate_tfidf(self.stats, self.wtf)
        self.assertEqual(set(tfidf), set(self.stats["terms"]))

    def test_zero_weights_of_any_numeric_type_are_accepted(self):
        wtf = copy.deepcopy(self.wtf)
        wtf["x"]["doc_b"] = 0
        wtf["x"]["doc_c"] = 0.0
        tn.calculate_tfidf(self.stats, wtf)

    def test_empty_and_wrong_container_types(self):
        for empty in ({}, [], None):
            with self.assertRaises(ValueError, msg=repr(empty)):
                tn.calculate_tfidf(self.stats, empty)
        with self.assertRaises(TypeError):
            tn.calculate_tfidf(self.stats, [("x", {})])

    def test_missing_term_is_rejected(self):
        wtf = copy.deepcopy(self.wtf)
        del wtf["z"]
        with self.assertRaises(ValueError) as context:
            tn.calculate_tfidf(self.stats, wtf)
        self.assertIn("z", str(context.exception))

    def test_unknown_term_is_rejected(self):
        wtf = copy.deepcopy(self.wtf)
        wtf["ghost"] = dict(wtf["x"])
        with self.assertRaises(KeyError):
            tn.calculate_tfidf(self.stats, wtf)

    def test_row_missing_a_document_is_rejected(self):
        wtf = copy.deepcopy(self.wtf)
        del wtf["x"]["doc_c"]
        with self.assertRaises(ValueError) as context:
            tn.calculate_tfidf(self.stats, wtf)
        self.assertIn("doc_c", str(context.exception))

    def test_row_with_unexpected_document_is_rejected(self):
        wtf = copy.deepcopy(self.wtf)
        wtf["x"]["doc_zzz"] = 1.0
        with self.assertRaises(ValueError) as context:
            tn.calculate_tfidf(self.stats, wtf)
        self.assertIn("doc_zzz", str(context.exception))

    def test_row_that_is_not_a_dictionary_is_rejected(self):
        wtf = copy.deepcopy(self.wtf)
        wtf["x"] = [1.0, 0.0, 0.0, 0.0]
        with self.assertRaises(TypeError):
            tn.calculate_tfidf(self.stats, wtf)

    def test_invalid_weights_are_rejected(self):
        for bad in BAD_NON_NEGATIVE_NUMBERS:
            wtf = copy.deepcopy(self.wtf)
            wtf["x"]["doc_a"] = bad
            with self.assertRaises(ValueError, msg=repr(bad)):
                tn.calculate_tfidf(self.stats, wtf)

    def test_bad_weight_is_found_in_any_row_not_just_the_first(self):
        wtf = copy.deepcopy(self.wtf)
        last_term = list(wtf)[-1]
        wtf[last_term]["doc_empty"] = float("nan")
        with self.assertRaises(ValueError) as context:
            tn.calculate_tfidf(self.stats, wtf)
        self.assertIn(last_term, str(context.exception))

    def test_valid_input_is_not_modified(self):
        before = copy.deepcopy(self.wtf)
        tn.calculate_tfidf(self.stats, self.wtf)
        self.assertEqual(self.wtf, before)


class TestNormalizeInputValidation(unittest.TestCase):

    def setUp(self):
        stats = build_member2_output(SMALL_DOCS)
        _, self.tfidf, self.norms, _ = run_pipeline_functions(stats)

    def test_valid_norms_are_accepted(self):
        out = tn.normalize_tfidf(self.tfidf, self.norms)
        self.assertEqual(set(out), set(self.tfidf))

    def test_zero_norm_is_valid_and_gives_zero_weights(self):
        out = tn.normalize_tfidf({"p": {"u": 0.0}}, {"u": 0})
        self.assertEqual(out, {"p": {"u": 0.0}})

    def test_empty_and_wrong_container_types(self):
        for empty in ({}, [], None):
            with self.assertRaises(ValueError, msg=repr(empty)):
                tn.normalize_tfidf(self.tfidf, empty)
        with self.assertRaises(TypeError):
            tn.normalize_tfidf(self.tfidf, [("doc_a", 1.0)])

    def test_missing_norm_is_rejected_and_named(self):
        norms = dict(self.norms)
        del norms["doc_b"]
        with self.assertRaises(ValueError) as context:
            tn.normalize_tfidf(self.tfidf, norms)
        self.assertIn("doc_b", str(context.exception))

    def test_norm_needed_only_by_a_later_row_is_still_required(self):
        tfidf = {"p": {"u": 1.0}, "q": {"v": 1.0}}
        with self.assertRaises(ValueError) as context:
            tn.normalize_tfidf(tfidf, {"u": 1.0})
        self.assertIn("v", str(context.exception))

    def test_invalid_norms_are_rejected_and_named(self):
        for bad in BAD_NON_NEGATIVE_NUMBERS:
            norms = dict(self.norms)
            norms["doc_a"] = bad
            with self.assertRaises(ValueError, msg=repr(bad)) as context:
                tn.normalize_tfidf(self.tfidf, norms)
            self.assertIn("doc_a", str(context.exception))

    def test_invalid_norm_never_produces_silent_zeros(self):
        # Before this check, NaN / negative / inf norms returned all zeros.
        for bad in (float("nan"), -1.0, float("inf")):
            with self.assertRaises(ValueError, msg=repr(bad)):
                tn.normalize_tfidf({"p": {"u": 0.3}}, {"u": bad})

    def test_extra_valid_norms_for_unused_documents_are_ignored(self):
        norms = dict(self.norms)
        norms["unused_doc"] = 5.0
        out = tn.normalize_tfidf(self.tfidf, norms)
        self.assertEqual(out, tn.normalize_tfidf(self.tfidf, self.norms))

    def test_tfidf_row_that_is_not_a_dictionary_is_rejected(self):
        with self.assertRaises(TypeError):
            tn.normalize_tfidf({"p": [1.0, 2.0]}, {"u": 1.0})

    def test_valid_input_is_not_modified(self):
        tfidf_before = copy.deepcopy(self.tfidf)
        norms_before = dict(self.norms)
        tn.normalize_tfidf(self.tfidf, self.norms)
        self.assertEqual(self.tfidf, tfidf_before)
        self.assertEqual(self.norms, norms_before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
