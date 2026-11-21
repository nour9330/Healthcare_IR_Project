
import json
import math
from pathlib import Path

from term_statistics import run_term_statistics


PROJECT_FOLDER = Path(__file__).resolve().parent.parent
OUTPUT_FILE = PROJECT_FOLDER / "outputs" / "tfidf_normalized.json"

def _validate_stats(stats):

    if not isinstance(stats, dict):
        raise TypeError("stats must be the dictionary returned by "
                        "run_term_statistics().")

    for key in ("N", "doc_ids", "terms"):
        if key not in stats:
            raise KeyError(f"stats is missing the required key '{key}'.")

    if not stats["doc_ids"] or stats["N"] <= 0:
        raise ValueError("No documents found in term statistics.")

    if not stats["terms"]:
        raise ValueError("No terms found in term statistics.")

    for term, data in stats["terms"].items():
        for key in ("idf", "raw_tf"):
            if key not in data:
                raise KeyError(f"Term '{term}' is missing '{key}'.")


def calculate_weighted_tf(stats):

    _validate_stats(stats)

    weighted_tf = {}

    for term, data in stats["terms"].items():

        weighted_tf[term] = {
            doc_id: (1 + math.log10(tf) if tf > 0 else 0.0)
            for doc_id, tf in data["raw_tf"].items()
        }

    return weighted_tf


def calculate_tfidf(stats, weighted_tf):

    _validate_stats(stats)

    if not weighted_tf:
        raise ValueError("weighted_tf is empty.")

    tfidf = {}

    for term, row in weighted_tf.items():

        if term not in stats["terms"]:
            raise KeyError(f"Term '{term}' not found in term statistics.")

        idf = stats["terms"][term]["idf"]

        tfidf[term] = {
            doc_id: weight * idf
            for doc_id, weight in row.items()
        }

    return tfidf

def calculate_l2_norms(tfidf):
    
    if not tfidf:
        raise ValueError("tfidf matrix is empty.")

    doc_ids = list(next(iter(tfidf.values())).keys())

    squared_sums = {doc_id: 0.0 for doc_id in doc_ids}

    for row in tfidf.values():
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

    normalized = {}

    for term, row in tfidf.items():

        normalized[term] = {
            doc_id: (weight / l2_norms[doc_id] if l2_norms[doc_id] > 0 else 0.0)
            for doc_id, weight in row.items()
        }

    return normalized


def save_results(results, output_file=OUTPUT_FILE):

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    return output_file


def _print_matrix(title, matrix, doc_ids, fmt="{:.4f}"):
    
    width = max(len(term) for term in matrix) + 2

    print(f"\n{title}")
    print("-" * (width + 9 * len(doc_ids)))
    print("Term".ljust(width) + "".join(d.rjust(9) for d in doc_ids))

    for term in sorted(matrix):
        cells = "".join(
            fmt.format(matrix[term][d]).rjust(9) for d in doc_ids
        )
        print(term.ljust(width) + cells)


def display_results(results):

    doc_ids = results["doc_ids"]
    n_terms = len(results["idf"])

    print("\n" + "=" * 60)
    print("MEMBER 3 - TF-IDF & L2 NORMALIZATION")
    print("=" * 60)
    print(f"Number of documents (N): {results['N']}")
    print(f"Number of terms        : {n_terms}")

    _print_matrix("Weighted TF: 1 + log10(TF)",
                  results["weighted_tf"], doc_ids)

    _print_matrix("TF-IDF Matrix", results["tfidf"], doc_ids)

    print("\nDocument Vector Lengths (L2 norms)")
    print("-" * 28)
    print("Document".ljust(12) + "L2 Norm".rjust(12))
    for doc_id in doc_ids:
        print(doc_id.ljust(12) + f"{results['l2_norms'][doc_id]:.4f}".rjust(12))

    _print_matrix("Normalized TF-IDF Matrix",
                  results["normalized_tfidf"], doc_ids)


def run_tfidf_normalization(show=True):
    

    try:
        stats = run_term_statistics(show=False)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"{error}\nMember 3 needs outputs/positional_index.json "
            "(Part A) to exist before it can run."
        ) from error

    _validate_stats(stats)

    weighted_tf = calculate_weighted_tf(stats)
    tfidf = calculate_tfidf(stats, weighted_tf)
    l2_norms = calculate_l2_norms(tfidf)
    normalized = normalize_tfidf(tfidf, l2_norms)

    results = {
        "N": stats["N"],
        "doc_ids": stats["doc_ids"],
        "raw_tf": {t: d["raw_tf"] for t, d in stats["terms"].items()},
        "weighted_tf": weighted_tf,
        "idf": {t: d["idf"] for t, d in stats["terms"].items()},
        "tfidf": tfidf,
        "l2_norms": l2_norms,
        "normalized_tfidf": normalized,
    }

    saved_to = save_results(results, OUTPUT_FILE)

    if show:
        display_results(results)

    print(f"\nTF-IDF results saved successfully at: {saved_to}")

    return results

if __name__ == "__main__":
    results = run_tfidf_normalization(show=True)
