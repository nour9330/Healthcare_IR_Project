import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from term_statistics import (
    POSITIONAL_INDEX_FILE,
    compute_term_statistics,
    load_positional_index,
    load_term_statistics,
    save_term_statistics,
)


class TestSmallExample(unittest.TestCase):
    """Hand-checkable example with 4 documents."""

    def setUp(self):
        self.index = {
            "a": {"d1": [1, 3, 5], "d2": [1]},
            "b": {"d1": [2]},
            "c": {"d3": [1], "d4": [1], "d2": [2], "d1": [4]},
        }

        self.stats = compute_term_statistics(
            self.index,
            ["d1", "d2", "d3", "d4"]
        )

    def test_n_and_doc_ids(self):
        self.assertEqual(self.stats["N"], 4)
        self.assertEqual(
            self.stats["doc_ids"],
            ["d1", "d2", "d3", "d4"]
        )

    def test_raw_tf_counts_positions(self):
        self.assertEqual(
            self.stats["terms"]["a"]["raw_tf"],
            {"d1": 3, "d2": 1, "d3": 0, "d4": 0}
        )

    def test_df_and_idf(self):
        self.assertEqual(self.stats["terms"]["a"]["df"], 2)

        self.assertAlmostEqual(
            self.stats["terms"]["a"]["idf"],
            math.log10(4 / 2)
        )

        self.assertEqual(self.stats["terms"]["b"]["df"], 1)

        self.assertAlmostEqual(
            self.stats["terms"]["c"]["idf"],
            0.0
        )  # Term appears in all documents.

    def test_every_term_has_every_document(self):
        expected_docs = {"d1", "d2", "d3", "d4"}

        for data in self.stats["terms"].values():
            self.assertEqual(
                set(data["raw_tf"]),
                expected_docs
            )

    def test_weighted_tf_is_not_present(self):
        """Weighted TF must not exist in the output."""

        for data in self.stats["terms"].values():
            self.assertNotIn("weighted_tf", data)

    def test_save_and_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:

            path = Path(tmp) / "nested" / "term_statistics.json"

            save_term_statistics(self.stats, path)

            self.assertEqual(
                load_term_statistics(path),
                self.stats
            )


class TestHealthcareReference(unittest.TestCase):
    """Checks against the reference values in the project PDF (Healthcare)."""

    @classmethod
    def setUpClass(cls):
        cls.index = load_positional_index(POSITIONAL_INDEX_FILE)

        cls.stats = compute_term_statistics(cls.index)

        cls.terms = cls.stats["terms"]

    def test_basic_counts(self):
        self.assertEqual(self.stats["N"], 10)

        self.assertEqual(len(self.terms), 28)

        self.assertEqual(
            self.stats["doc_ids"],
            [f"d{i}" for i in range(1, 11)]
        )

    def test_raw_tf_reference(self):
        expected = {
            ("patient", "d5"): 3,
            ("patient", "d9"): 2,
            ("patient", "d3"): 0,
            ("care", "d5"): 2,
            ("care", "d1"): 1,
            ("monitoring", "d9"): 2,
            ("monitoring", "d2"): 1,
            ("medical", "d3"): 1,
            ("and", "d8"): 1,
            ("and", "d1"): 0,
        }

        for (term, doc), value in expected.items():

            self.assertEqual(
                self.terms[term]["raw_tf"][doc],
                value,
                f"{term}/{doc}"
            )

    def test_df_reference(self):
        expected = {
            "and": 1,
            "care": 4,
            "careful": 1,
            "clinical": 3,
            "data": 1,
            "health": 1,
            "hospital": 1,
            "improve": 1,
            "improves": 1,
            "information": 1,
            "medical": 5,
            "monitoring": 2,
            "needs": 1,
            "patient": 9,
            "provide": 1,
            "records": 2,
            "recovery": 2,
            "research": 3,
            "safety": 3,
            "services": 1,
            "staff": 1,
            "support": 1,
            "supports": 2,
            "systems": 1,
            "teams": 1,
            "through": 1,
            "treatment": 3,
            "uses": 1,
        }

        for term, df in expected.items():

            self.assertEqual(
                self.terms[term]["df"],
                df,
                term
            )

    def test_idf_reference(self):
        expected = {
            "and": 1.0,
            "care": 0.3979,
            "clinical": 0.5229,
            "medical": 0.3010,
            "monitoring": 0.6990,
            "patient": 0.0458,
            "records": 0.6990,
            "research": 0.5229,
            "safety": 0.5229,
            "treatment": 0.5229,
        }

        for term, idf in expected.items():

            self.assertAlmostEqual(
                self.terms[term]["idf"],
                idf,
                places=4,
                msg=term
            )

    def test_tf_df_consistency(self):
        """
        DF must equal the number of documents with raw TF > 0,
        and must match the positional index.
        """

        for term, data in self.terms.items():

            docs_with_term = [
                doc
                for doc, tf in data["raw_tf"].items()
                if tf > 0
            ]

            self.assertEqual(
                data["df"],
                len(docs_with_term)
            )

            self.assertEqual(
                set(docs_with_term),
                set(self.index[term])
            )

    def test_no_weighted_tf_in_healthcare_output(self):
        """Check that no term contains weighted_tf."""

        for term, data in self.terms.items():

            self.assertNotIn(
                "weighted_tf",
                data,
                f"weighted_tf should not exist for term: {term}"
            )


class TestSavedJson(unittest.TestCase):

    def test_json_is_valid_and_complete(self):

        stats = compute_term_statistics(
            load_positional_index(POSITIONAL_INDEX_FILE)
        )

        with tempfile.TemporaryDirectory() as tmp:

            path = Path(tmp) / "term_statistics.json"

            save_term_statistics(stats, path)

            with open(path, encoding="utf-8") as file:
                data = json.load(file)

        # Check the main JSON structure.
        self.assertEqual(
            set(data),
            {"N", "doc_ids", "terms"}
        )

        # Check every term structure.
        for entry in data["terms"].values():

            self.assertEqual(
                set(entry),
                {"df", "idf", "raw_tf"}
            )

            # Every document must have a Raw TF value.
            self.assertEqual(
                set(entry["raw_tf"]),
                set(data["doc_ids"])
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)