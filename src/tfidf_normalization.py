
import json
import math
from pathlib import Path


PROJECT_FOLDER = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_FOLDER / "outputs" / "term_statistics.json"
OUTPUT_FILE = PROJECT_FOLDER / "outputs" / "tfidf_normalized.json"

def load_term_statistics_file(input_file=None):
    
    path = Path(input_file) if input_file is not None else INPUT_FILE

    if not path.exists():
        raise FileNotFoundError(
            f"Member 2 output not found at {path}. "
            "Run Member 2 (term_statistics.py) first so that it creates "
            "outputs/term_statistics.json."
        )

    if not path.is_file():
        raise ValueError(f"{path} is not a file.")

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON in {path} "
            f"(line {error.lineno}, column {error.colno}): {error.msg}"
        ) from error

    except UnicodeDecodeError as error:
        raise ValueError(f"{path} is not valid UTF-8 text.") from error


def _is_number(value):
    
    return (isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value))


def _is_non_negative_number(value):
    """True for a finite int/float (bool excluded) that is >= 0."""
    return _is_number(value) and value >= 0


def _is_non_negative_int(value):
    """True for an int (bool excluded) that is >= 0. Floats are rejected."""
    return (isinstance(value, int)
            and not isinstance(value, bool)
            and value >= 0)


def _validate_stats(stats):
    
    if not isinstance(stats, dict):
        raise TypeError("Term statistics must be a JSON object (dictionary) "
                        "with the keys 'N', 'doc_ids' and 'terms'.")

    for key in ("N", "doc_ids", "terms"):
        if key not in stats:
            raise KeyError(f"Term statistics are missing the required key "
                           f"'{key}'.")

    doc_ids = stats["doc_ids"]
    terms = stats["terms"]

    if not isinstance(doc_ids, list) or not doc_ids:
        raise ValueError("No documents found in term statistics.")

    if len(set(doc_ids)) != len(doc_ids):
        raise ValueError("'doc_ids' contains duplicate document ids.")

    if isinstance(stats["N"], bool) or stats["N"] != len(doc_ids):
        raise ValueError(
            f"N ({stats['N']}) does not match the number of "
            f"documents in doc_ids ({len(doc_ids)}).")

    if not isinstance(terms, dict) or not terms:
        raise ValueError("No terms found in term statistics.")

    expected_docs = set(doc_ids)

    for term, data in terms.items():

        if not isinstance(data, dict):
            raise TypeError(f"Entry for term '{term}' must be a dictionary.")

        for key in ("idf", "raw_tf"):
            if key not in data:
                raise KeyError(f"Term '{term}' is missing '{key}'.")

        if not _is_non_negative_number(data["idf"]):
            raise ValueError(
                f"Term '{term}' has an invalid IDF: {data['idf']!r}.")

        raw_tf = data["raw_tf"]

        if not isinstance(raw_tf, dict):
            raise TypeError(f"'raw_tf' of term '{term}' must be a dictionary.")

        if set(raw_tf) != expected_docs:
            missing = sorted(expected_docs - set(raw_tf))
            extra = sorted(set(raw_tf) - expected_docs)
            raise ValueError(
                f"'raw_tf' of term '{term}' does not match doc_ids "
                f"(missing: {missing}, unexpected: {extra}).")

        for doc_id, tf in raw_tf.items():
            if not _is_non_negative_int(tf):
                raise ValueError(
                    f"Invalid raw TF for term '{term}' in {doc_id}: {tf!r} "
                    "(raw TF must be a non-negative integer).")



def calculate_weighted_tf(stats):
    
    _validate_stats(stats)

    weighted_tf = {}

    for term, data in stats["terms"].items():

        raw_tf = data["raw_tf"]

        weighted_tf[term] = {
            doc_id: (1 + math.log10(raw_tf[doc_id])
                     if raw_tf[doc_id] > 0 else 0.0)
            for doc_id in stats["doc_ids"]
        }

    return weighted_tf


def calculate_tfidf(stats, weighted_tf):
   
    _validate_stats(stats)

    if not weighted_tf:
        raise ValueError("weighted_tf is empty.")

    if not isinstance(weighted_tf, dict):
        raise TypeError("weighted_tf must be a dictionary "
                        "{term: {doc_id: weight}}.")

    # weighted_tf must contain exactly the terms of Member 2's statistics
    for term in weighted_tf:
        if term not in stats["terms"]:
            raise KeyError(f"Term '{term}' not found in term statistics.")

    missing_terms = [t for t in stats["terms"] if t not in weighted_tf]
    if missing_terms:
        raise ValueError(
            f"weighted_tf is missing {len(missing_terms)} term(s) that exist "
            f"in the term statistics, e.g. {missing_terms[:5]}.")

    # every row must contain exactly the documents of doc_ids,
    # with finite, non-negative weights
    expected_docs = set(stats["doc_ids"])

    for term, row in weighted_tf.items():

        if not isinstance(row, dict):
            raise TypeError(
                f"weighted_tf row of term '{term}' must be a dictionary.")

        if set(row) != expected_docs:
            missing = sorted(expected_docs - set(row))
            extra = sorted(set(row) - expected_docs)
            raise ValueError(
                f"weighted_tf row of term '{term}' does not match doc_ids "
                f"(missing: {missing}, unexpected: {extra}).")

        for doc_id, weight in row.items():
            if not _is_non_negative_number(weight):
                raise ValueError(
                    f"Invalid weighted TF for term '{term}' in {doc_id}: "
                    f"{weight!r} (must be a finite, non-negative number).")

    tfidf = {}


    for term, row in weighted_tf.items():

        idf = stats["terms"][term]["idf"]

        tfidf[term] = {
            doc_id: weight * idf
            for doc_id, weight in row.items()
        }

    return tfidf


def calculate_l2_norms(tfidf):

    if not tfidf:
        raise ValueError("tfidf matrix is empty.")

    # Document IDs in their original order (taken from the first term row)
    doc_ids = list(next(iter(tfidf.values())).keys())
    expected_docs = set(doc_ids)

    squared_sums = {doc_id: 0.0 for doc_id in doc_ids}

    for term, row in tfidf.items():

        if set(row) != expected_docs:
            raise ValueError(
                f"Row of term '{term}' does not contain the same documents "
                "as the other rows of the TF-IDF matrix.")

        for doc_id in doc_ids:
            squared_sums[doc_id] += row[doc_id] ** 2

    return {
        doc_id: math.sqrt(total)
        for doc_id, total in squared_sums.items()
    }


def normalize_tfidf(tfidf, l2_norms):
    

    if not tfidf:
        raise ValueError("tfidf matrix is empty.")

    if not l2_norms:
        raise ValueError("l2_norms is empty.")

    if not isinstance(l2_norms, dict):
        raise TypeError("l2_norms must be a dictionary {doc_id: norm}.")

    # documents that need a norm = every document found in the TF-IDF rows
    required_docs = []
    for term, row in tfidf.items():
        if not isinstance(row, dict):
            raise TypeError(f"TF-IDF row of term '{term}' must be a "
                            "dictionary.")
        for doc_id in row:
            if doc_id not in required_docs:
                required_docs.append(doc_id)

    missing = [doc_id for doc_id in required_docs if doc_id not in l2_norms]
    if missing:
        raise ValueError(f"No L2 norm available for documents {missing}.")

    for doc_id in required_docs:
        if not _is_non_negative_number(l2_norms[doc_id]):
            raise ValueError(
                f"Invalid L2 norm for document {doc_id}: {l2_norms[doc_id]!r} "
                "(must be a finite, non-negative number).")

    normalized = {}

    for term, row in tfidf.items():

        normalized[term] = {
            doc_id: (weight / l2_norms[doc_id] if l2_norms[doc_id] > 0 else 0.0)
            for doc_id, weight in row.items()
        }

    return normalized


def save_results(results, output_file=None):
    """Save the results dictionary as JSON (creates outputs/ if needed)."""

    output_file = Path(output_file) if output_file is not None else OUTPUT_FILE
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    return output_file


def _column_width(doc_ids):
    """Column width that fits the longest document id."""
    return max(9, max(len(doc_id) for doc_id in doc_ids) + 2)


def _print_matrix(title, matrix, doc_ids, fmt="{:.4f}"):
    """Print a {term: {doc: value}} matrix as a table."""

    width = max(len(term) for term in matrix) + 2
    col = _column_width(doc_ids)

    print(f"\n{title}")
    print("-" * (width + col * len(doc_ids)))
    print("Term".ljust(width) + "".join(d.rjust(col) for d in doc_ids))

    for term in sorted(matrix):
        cells = "".join(
            fmt.format(matrix[term][d]).rjust(col) for d in doc_ids
        )
        print(term.ljust(width) + cells)


def display_results(results):
    """Print a clear summary of every calculated result."""

    doc_ids = results["doc_ids"]
    n_terms = len(results["idf"])
    id_width = max(12, max(len(d) for d in doc_ids) + 2)

    print("\n" + "=" * 60)
    print("MEMBER 3 - TF-IDF & L2 NORMALIZATION")
    print("=" * 60)
    print(f"Number of documents (N): {results['N']}")
    print(f"Number of terms        : {n_terms}")

    _print_matrix("Weighted TF: 1 + log10(TF)",
                  results["weighted_tf"], doc_ids)

    _print_matrix("TF-IDF Matrix", results["tfidf"], doc_ids)

    print("\nDocument Vector Lengths (L2 norms)")
    print("-" * (id_width + 12))
    print("Document".ljust(id_width) + "L2 Norm".rjust(12))
    for doc_id in doc_ids:
        print(doc_id.ljust(id_width)
              + f"{results['l2_norms'][doc_id]:.4f}".rjust(12))

    _print_matrix("Normalized TF-IDF Matrix",
                  results["normalized_tfidf"], doc_ids)


def run_tfidf_normalization(show=True, input_file=None, output_file=None):
    

    stats = load_term_statistics_file(input_file)

    _validate_stats(stats)

    doc_ids = list(stats["doc_ids"])

    weighted_tf = calculate_weighted_tf(stats)
    tfidf = calculate_tfidf(stats, weighted_tf)
    l2_norms = calculate_l2_norms(tfidf)
    normalized = normalize_tfidf(tfidf, l2_norms)

    results = {
        "N": stats["N"],
        "doc_ids": doc_ids,
        "raw_tf": {
            term: {doc_id: data["raw_tf"][doc_id] for doc_id in doc_ids}
            for term, data in stats["terms"].items()
        },
        "weighted_tf": weighted_tf,
        "idf": {term: data["idf"] for term, data in stats["terms"].items()},
        "tfidf": tfidf,
        "l2_norms": l2_norms,
        "normalized_tfidf": normalized,
    }

    saved_to = save_results(results, output_file)

    if show:
        display_results(results)

    print(f"\nTF-IDF results saved successfully at: {saved_to}")

    return results


if __name__ == "__main__":
    results = run_tfidf_normalization(show=True)
