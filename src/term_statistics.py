"""
term_statistics.py
------------------
Member 2 - TF, DF, IDF

Everything is inside ONE function:  run_term_statistics(...)

    from term_statistics import run_term_statistics
    stats = run_term_statistics(positional_index)        # in main.py

The function works with ANY dataset (any number of documents / any terms):
nothing is hard-coded - N, document IDs and terms are all taken from the
positional index that is passed in, and term_statistics.json is generated
from that data every time it runs.

Formulas (log base 10):
    Raw TF      = number of positions of the term in the document
    Weighted TF = 1 + log10(raw TF)  if raw TF > 0, else 0
    DF          = number of documents containing the term
    IDF         = log10(N / DF)

Structure of the output JSON:
{
    "N": 10,
    "doc_ids": ["d1", ..., "d10"],
    "terms": {
        "care": {
            "df": 4,
            "idf": 0.3979...,
            "raw_tf":      {"d1": 1, "d2": 0, ...},
            "weighted_tf": {"d1": 1.0, "d2": 0.0, ...}
        }
    }
}
Every term has an entry for EVERY document (0 if the term is absent).
"""

import json
import math
import re
from pathlib import Path

PROJECT_FOLDER = Path(__file__).resolve().parent.parent
DEFAULT_INDEX_FILE = PROJECT_FOLDER / "outputs" / "positional_index.json"
DEFAULT_OUTPUT_FILE = PROJECT_FOLDER / "outputs" / "term_statistics.json"


def run_term_statistics(
    positional_index=None,
    index_file=None,
    dataset_folder=None,
    output_file=None,
    show=True,
):
    """
    Compute TF, Weighted TF, DF and IDF, display them, and save them as JSON.

    Parameters (all optional)
    -------------------------
    positional_index : dict
        {term: {doc_id: [positions]}} - the output of build_positional_index().
        If None, it is loaded from `index_file`.
    index_file : str | Path
        JSON file of the positional index (used only when positional_index
        is None). Default: outputs/positional_index.json
    dataset_folder : str | Path
        Optional. If given, every *.txt file in it counts as a document, so N
        is the real number of documents even if a document has no terms.
        If None, the documents are taken from the positional index itself.
    output_file : str | Path
        Where to save the JSON. Default: outputs/term_statistics.json
    show : bool
        Print the TF / Weighted TF / DF-IDF tables.

    Returns
    -------
    dict : {"N": ..., "doc_ids": [...], "terms": {...}}
    """

    # ---- 1. Get the positional index (from argument or from JSON file) ----
    if positional_index is None:
        index_path = Path(index_file) if index_file else DEFAULT_INDEX_FILE
        if not index_path.exists():
            raise FileNotFoundError(
                f"Positional index not found at {index_path}. "
                "Run the positional index step first or pass positional_index."
            )
        with open(index_path, "r", encoding="utf-8") as file:
            positional_index = json.load(file)

    if not positional_index:
        raise ValueError("The positional index is empty.")

    # ---- 2. Collect document IDs (natural order: d1, d2, ..., d10) ----
    doc_set = set()
    for postings in positional_index.values():
        doc_set.update(postings.keys())
    if dataset_folder is not None:
        folder = Path(dataset_folder)
        if not folder.exists():
            raise FileNotFoundError(f"Dataset folder not found: {folder}")
        doc_set.update(p.stem for p in folder.glob("*.txt"))

    def natural_key(text):
        return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", text)]

    doc_ids = sorted(doc_set, key=natural_key)
    n_docs = len(doc_ids)

    # ---- 3. Raw TF, Weighted TF, DF, IDF for every term ----
    terms = {}
    for term in sorted(positional_index):
        postings = positional_index[term]

        raw_tf = {doc: len(postings.get(doc, [])) for doc in doc_ids}
        weighted_tf = {
            doc: (1 + math.log10(tf)) if tf > 0 else 0.0 for doc, tf in raw_tf.items()
        }
        df = sum(1 for tf in raw_tf.values() if tf > 0)
        idf = math.log10(n_docs / df) if df > 0 else 0.0

        terms[term] = {
            "df": df,
            "idf": idf,
            "raw_tf": raw_tf,
            "weighted_tf": weighted_tf,
        }

    stats = {"N": n_docs, "doc_ids": doc_ids, "terms": terms}

    # ---- 4. Save to JSON (generated from the data given, never static) ----
    out_path = Path(output_file) if output_file else DEFAULT_OUTPUT_FILE
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as file:
        json.dump(stats, file, indent=4, ensure_ascii=False)

    # ---- 5. Display the results ----
    if show:
        name_w = max(len(t) for t in terms) + 2
        line = "-" * (name_w + 9 * n_docs)
        header = "Term".ljust(name_w) + "".join(d.rjust(9) for d in doc_ids)

        print("\nTerm Frequency (Raw TF)")
        print(line)
        print(header)
        for term, data in terms.items():
            print(term.ljust(name_w) + "".join(str(data["raw_tf"][d]).rjust(9) for d in doc_ids))

        print("\nWeighted TF: 1 + log10(TF)")
        print(line)
        print(header)
        for term, data in terms.items():
            cells = "".join(
                (f"{data['weighted_tf'][d]:.4f}" if data["weighted_tf"][d] else "0").rjust(9)
                for d in doc_ids
            )
            print(term.ljust(name_w) + cells)

        print(f"\nDocument Frequency (DF) and Inverse Document Frequency (IDF)   [N = {n_docs}]")
        print("-" * (name_w + 26))
        print("Term".ljust(name_w) + "DF".rjust(6) + "IDF = log10(N/DF)".rjust(20))
        for term, data in terms.items():
            print(term.ljust(name_w) + str(data["df"]).rjust(6) + f"{data['idf']:.4f}".rjust(20))

    print(f"\nTerm statistics saved successfully at: {out_path}")
    return stats


if __name__ == "__main__":
    run_term_statistics()