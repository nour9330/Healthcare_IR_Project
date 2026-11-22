import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from term_statistics import DEFAULT_INDEX_FILE, run_term_statistics


def run(index, **kwargs):
    """Run into a temp folder so the tests never touch the real outputs."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "sub" / "stats.json"
        stats = run_term_statistics(index, output_file=out, show=False, **kwargs)
        with open(out, encoding="utf-8") as f:
            saved = json.load(f)
    return stats, saved


class TestSmallExample(unittest.TestCase):
    def setUp(self):
        self.index = {
            "a": {"d1": [1, 3, 5], "d2": [1]},
            "b": {"d1": [2]},
            "c": {"d3": [1], "d4": [1], "d2": [2], "d1": [4]},
        }
        self.stats, self.saved = run(self.index)

    def test_n_and_doc_ids(self):
        self.assertEqual(self.stats["N"], 4)
        self.assertEqual(self.stats["doc_ids"], ["d1", "d2", "d3", "d4"])

    def test_raw_and_weighted_tf(self):
        a = self.stats["terms"]["a"]
        self.assertEqual(a["raw_tf"], {"d1": 3, "d2": 1, "d3": 0, "d4": 0})
        self.assertAlmostEqual(a["weighted_tf"]["d1"], 1 + math.log10(3))
        self.assertEqual(a["weighted_tf"]["d3"], 0.0)

    def test_df_idf(self):
        self.assertEqual(self.stats["terms"]["a"]["df"], 2)
        self.assertAlmostEqual(self.stats["terms"]["a"]["idf"], math.log10(2))
        self.assertAlmostEqual(self.stats["terms"]["c"]["idf"], 0.0)

    def test_json_matches_returned_stats(self):
        self.assertEqual(self.saved, self.stats)


class TestFlexibility(unittest.TestCase):
    """Works with any data - different size, ids and terms."""

    def test_technology_like_data_with_12_docs(self):
        index = {"machine": {f"d{i}": [1] for i in range(1, 13)}, "rare": {"d11": [2, 4]}}
        stats, _ = run(index)
        self.assertEqual(stats["N"], 12)
        self.assertEqual(stats["doc_ids"][-1], "d12")          # natural order
        self.assertEqual(stats["terms"]["rare"]["df"], 1)
        self.assertAlmostEqual(stats["terms"]["rare"]["idf"], math.log10(12))
        self.assertAlmostEqual(stats["terms"]["rare"]["weighted_tf"]["d11"], 1 + math.log10(2))

    def test_non_d_numbered_doc_ids(self):
        stats, _ = run({"x": {"docB": [1], "docA": [1, 2]}})
        self.assertEqual(stats["doc_ids"], ["docA", "docB"])

    def test_index_loaded_from_json_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            idx = Path(tmp) / "my_index.json"
            idx.write_text(json.dumps({"hello": {"d1": [1], "d2": [3]}}), encoding="utf-8")
            out = Path(tmp) / "out.json"
            stats = run_term_statistics(index_file=idx, output_file=out, show=False)
            self.assertTrue(out.exists())
        self.assertEqual(stats["N"], 2)

    def test_dataset_folder_counts_documents_without_terms(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("d1", "d2", "d3"):
                (Path(tmp) / f"{name}.txt").write_text("x", encoding="utf-8")
            stats, _ = run({"x": {"d1": [1]}}, dataset_folder=tmp)
        self.assertEqual(stats["N"], 3)
        self.assertAlmostEqual(stats["terms"]["x"]["idf"], math.log10(3))

    def test_errors(self):
        with self.assertRaises(ValueError):
            run_term_statistics({}, show=False)
        with self.assertRaises(FileNotFoundError):
            run_term_statistics(index_file="no_such_file.json", show=False)


@unittest.skipUnless(DEFAULT_INDEX_FILE.exists(), "positional_index.json not found")
class TestHealthcareReference(unittest.TestCase):
    """Checks against the reference values in the project PDF."""

    @classmethod
    def setUpClass(cls):
        with open(DEFAULT_INDEX_FILE, encoding="utf-8") as f:
            cls.index = json.load(f)
        cls.stats, _ = run(cls.index)
        cls.terms = cls.stats["terms"]

    def test_counts(self):
        self.assertEqual(self.stats["N"], 10)
        self.assertEqual(len(self.terms), 28)

    def test_raw_tf(self):
        for (t, d), v in {("patient", "d5"): 3, ("patient", "d9"): 2, ("care", "d5"): 2,
                          ("monitoring", "d9"): 2, ("and", "d8"): 1, ("and", "d1"): 0}.items():
            self.assertEqual(self.terms[t]["raw_tf"][d], v)

    def test_weighted_tf(self):
        for (t, d), v in {("care", "d5"): 1.3010, ("patient", "d5"): 1.4771,
                          ("patient", "d9"): 1.3010, ("patient", "d3"): 0.0}.items():
            self.assertAlmostEqual(self.terms[t]["weighted_tf"][d], v, places=4)

    def test_df_idf(self):
        df = {"and": 1, "care": 4, "clinical": 3, "medical": 5, "monitoring": 2,
              "patient": 9, "records": 2, "research": 3, "safety": 3, "treatment": 3}
        idf = {"and": 1.0, "care": 0.3979, "clinical": 0.5229, "medical": 0.3010,
               "monitoring": 0.6990, "patient": 0.0458, "records": 0.6990,
               "research": 0.5229, "safety": 0.5229, "treatment": 0.5229}
        for t, v in df.items():
            self.assertEqual(self.terms[t]["df"], v)
        for t, v in idf.items():
            self.assertAlmostEqual(self.terms[t]["idf"], v, places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)