"""
term_statistics.py
------------------
Member 2 - Raw TF, DF, IDF

Input : outputs/positional_index.json
        (produced by Part A - positional_index.py)

Output: outputs/term_statistics.json
        (consumed by the next project member)

Formulas (log base 10):
    Raw TF = number of positions of the term in the document
    DF     = number of documents containing the term
    IDF    = log10(N / DF), where N = total number of documents

Structure of term_statistics.json:
{
    "N": 10,
    "doc_ids": ["d1", "d2", ..., "d10"],
    "terms": {
        "care": {
            "df": 4,
            "idf": 0.39794...,
            "raw_tf": {
                "d1": 1,
                "d2": 0,
                ...
                "d10": 0
            }
        },
        ...
    }
}

Every term has an entry for EVERY document.
If the term does not exist in a document, its TF = 0.
"""

import json
import math
from pathlib import Path


PROJECT_FOLDER = Path(__file__).resolve().parent.parent
DATASET_FOLDER = PROJECT_FOLDER / "dataset"
POSITIONAL_INDEX_FILE = PROJECT_FOLDER / "outputs" / "positional_index.json"
OUTPUT_FILE = PROJECT_FOLDER / "outputs" / "term_statistics.json"


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def _doc_sort_key(doc_id):
    """Sort d1, d2, ..., d10 numerically (not d1, d10, d2)."""
    return int(doc_id[1:])


def load_positional_index(path=POSITIONAL_INDEX_FILE):
    """Load the positional index JSON created in Part A."""

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Positional index not found at {path}. "
            "Run positional_index.py first."
        )

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_all_doc_ids(positional_index, dataset_folder=DATASET_FOLDER):
    """
    Return the sorted list of all document IDs.

    Uses the dataset folder if available.
    Otherwise, falls back to the document IDs found in the index.
    """

    dataset_folder = Path(dataset_folder)
    doc_ids = set()

    if dataset_folder.exists():
        doc_ids.update(
            p.stem for p in dataset_folder.glob("*.txt")
        )

    for postings in positional_index.values():
        doc_ids.update(postings.keys())

    return sorted(doc_ids, key=_doc_sort_key)


# ----------------------------------------------------------------------
# Core Calculations
# ----------------------------------------------------------------------

def compute_raw_tf(positional_index, doc_ids):
    """
    Calculate Raw TF matrix.

    Raw TF = number of positions of a term in a document.

    Returns:
        {
            term: {
                doc_id: frequency
            }
        }

    Missing terms in documents get TF = 0.
    """

    raw_tf = {}

    for term in sorted(positional_index):

        postings = positional_index[term]

        raw_tf[term] = {
            doc: len(postings.get(doc, []))
            for doc in doc_ids
        }

    return raw_tf


def compute_df(raw_tf):
    """
    Calculate Document Frequency (DF).

    DF = number of documents containing the term.
    """

    df = {}

    for term, row in raw_tf.items():

        df[term] = sum(
            1 for tf in row.values() if tf > 0
        )

    return df


def compute_idf(df, n_docs):
    """
    Calculate Inverse Document Frequency (IDF).

    IDF = log10(N / DF)
    """

    return {
        term: math.log10(n_docs / document_frequency)
        for term, document_frequency in df.items()
    }


def compute_term_statistics(positional_index, doc_ids=None):
    """
    Main calculation function.

    Takes the positional index dictionary and returns:

    {
        "N": number_of_documents,
        "doc_ids": [...],
        "terms": {
            term: {
                "df": ...,
                "idf": ...,
                "raw_tf": {...}
            }
        }
    }
    """

    if doc_ids is None:
        doc_ids = get_all_doc_ids(positional_index)

    n_docs = len(doc_ids)

    if n_docs == 0:
        raise ValueError("No documents found.")

    raw_tf = compute_raw_tf(positional_index, doc_ids)

    df = compute_df(raw_tf)

    idf = compute_idf(df, n_docs)

    terms = {}

    for term in raw_tf:

        terms[term] = {
            "df": df[term],
            "idf": idf[term],
            "raw_tf": raw_tf[term]
        }

    return {
        "N": n_docs,
        "doc_ids": doc_ids,
        "terms": terms
    }


# ----------------------------------------------------------------------
# Save / Load
# ----------------------------------------------------------------------

def save_term_statistics(stats, output_file=OUTPUT_FILE):
    """Save term statistics to JSON."""

    output_file = Path(output_file)

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output_file, "w", encoding="utf-8") as file:

        json.dump(
            stats,
            file,
            indent=4,
            ensure_ascii=False
        )

    return output_file


def load_term_statistics(path=OUTPUT_FILE):
    """Load term_statistics.json for use by other team members."""

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


# ----------------------------------------------------------------------
# Display
# ----------------------------------------------------------------------

def _print_matrix(title, stats, key, fmt):

    doc_ids = stats["doc_ids"]

    width = max(
        len(term) for term in stats["terms"]
    ) + 2

    print(f"\n{title}")

    print("-" * (width + 9 * len(doc_ids)))

    print(
        "Term".ljust(width)
        + "".join(doc.rjust(9) for doc in doc_ids)
    )

    for term, data in stats["terms"].items():

        cells = "".join(
            fmt(data[key][doc]).rjust(9)
            for doc in doc_ids
        )

        print(term.ljust(width) + cells)


def display_raw_tf(stats):
    """Display Raw TF matrix."""

    _print_matrix(
        "Term Frequency (Raw TF)",
        stats,
        "raw_tf",
        lambda value: str(value)
    )


def display_df_idf(stats):
    """Display DF and IDF for every term."""

    width = max(
        len(term) for term in stats["terms"]
    ) + 2

    print(
        "\nDocument Frequency (DF) "
        "and Inverse Document Frequency (IDF)"
    )

    print(f"N = {stats['N']}")

    print("-" * (width + 24))

    print(
        "Term".ljust(width)
        + "DF".rjust(6)
        + "IDF = log10(N/DF)".rjust(20)
    )

    for term, data in stats["terms"].items():

        print(
            term.ljust(width)
            + str(data["df"]).rjust(6)
            + f"{data['idf']:.4f}".rjust(20)
        )


def display_all(stats):
    """Display all calculated statistics."""

    display_raw_tf(stats)

    display_df_idf(stats)


# ----------------------------------------------------------------------
# Entry Point
# ----------------------------------------------------------------------

def run_term_statistics(positional_index=None, show=True):
    """
    Full pipeline for Member 2.

    Steps:
    1. Load positional index if not provided.
    2. Calculate Raw TF.
    3. Calculate DF.
    4. Calculate IDF.
    5. Save term_statistics.json.
    6. Display results if show=True.

    Returns:
        The complete statistics dictionary.
    """

    if positional_index is None:

        positional_index = load_positional_index()

    stats = compute_term_statistics(positional_index)

    saved_to = save_term_statistics(stats)

    if show:
        display_all(stats)

    print(
        f"\nTerm statistics saved successfully at: {saved_to}"
    )

    return stats


if __name__ == "__main__":

    run_term_statistics()