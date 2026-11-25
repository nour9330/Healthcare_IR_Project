"""
main.py
-------
Full Pipeline Integration for the Healthcare Information Retrieval Project.

Runs all stages in order:
    1. Positional Index (positional_index.py - PySpark)
    2. Term Statistics: TF, DF, IDF (term_statistics.py)
    3. TF-IDF & L2 Normalization (tfidf_normalization.py)
    4. Exact Phrase Matching (phrase_queries.py)
    5. Phrase Query Similarity & Ranking (similarity_ranking.py)
    6. Boolean Queries (AND, AND NOT) & Ranking (boolean_queries.py)
"""

import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

SRC_FOLDER = Path(__file__).resolve().parent
if str(SRC_FOLDER) not in sys.path:
    sys.path.insert(0, str(SRC_FOLDER))

from term_statistics import run_term_statistics
from tfidf_normalization import run_tfidf_normalization
from phrase_queries import phrase_search
from similarity_ranking import run_similarity_ranking
from boolean_queries import run_boolean_queries


PROJECT_FOLDER = SRC_FOLDER.parent
DATASET_FOLDER = PROJECT_FOLDER / "dataset"
POSITIONAL_INDEX_FILE = PROJECT_FOLDER / "outputs" / "positional_index.json"

PHRASE_QUERIES = [
    "patient care",
    "medical research",
]

BOOLEAN_QUERIES = [
    "patient care AND medical research",
    "patient care AND NOT medical research",
]


def run_clean(func, *args, **kwargs):
    """Run a team function and remove 'MEMBER X - ' prefixes from its output."""
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        result = func(*args, **kwargs)
    output = buffer.getvalue()
    output = output.replace("MEMBER 3 - ", "").replace("MEMBER 5 - ", "")
    print(output, end="")
    return result


def display_positional_index(positional_index):
    print("\n" + "=" * 60)
    print("POSITIONAL INDEX")
    print("=" * 60)
    for term in sorted(positional_index):
        postings = positional_index[term]
        formatted = ", ".join(
            f"{doc_id}: {positions}" for doc_id, positions in postings.items()
        )
        print(f"{term.ljust(15)} -> {formatted}")


def display_phrase_matches(phrases, positional_index):
    print("\n" + "=" * 60)
    print("PHRASE MATCHING")
    print("=" * 60)
    for phrase in phrases:
        matches = phrase_search(phrase, positional_index=positional_index)
        print(f'\nPhrase query: "{phrase}"')
        print("-" * 60)
        if not matches:
            print("No matching documents.")
            continue
        for doc_id, info in matches.items():
            print(
                f"  {doc_id}: starting positions = {info['starting_positions']}, "
                f"token ranges = {info['token_ranges']}"
            )


def main():
    print("\n" + "#" * 60)
    print("HEALTHCARE INFORMATION RETRIEVAL SYSTEM - FULL PIPELINE")
    print("#" * 60)

    # 1. Positional Index (PySpark)
    try:
        from positional_index import build_positional_index

        positional_index = build_positional_index(DATASET_FOLDER)
    except Exception as error:
        if POSITIONAL_INDEX_FILE.exists():
            print(
                f"\n[Info] Spark Positional Index skipped ({error})."
                f"\nLoading existing index from: {POSITIONAL_INDEX_FILE}"
            )
            with open(POSITIONAL_INDEX_FILE, "r", encoding="utf-8") as file:
                positional_index = json.load(file)
        else:
            raise

    display_positional_index(positional_index)

    # 2. Term Statistics (TF, DF, IDF)
    stats = run_term_statistics(
    positional_index=positional_index,
    dataset_folder=DATASET_FOLDER,
    show=True,
  )
    # 3. TF-IDF & L2 Normalization
    tfidf_results = run_clean(
    run_tfidf_normalization,
    input_file=PROJECT_FOLDER / "outputs" / "term_statistics.json",
    show=True,
  )
    # 4. Phrase Matching
    display_phrase_matches(PHRASE_QUERIES, positional_index)

    # 5. Query-Document Similarity & Ranking
    run_clean(
        run_similarity_ranking,
        queries=PHRASE_QUERIES,
        tfidf_data=tfidf_results,
        positional_index=positional_index,
        show=True,
    )

    # 6. Boolean Queries (AND, AND NOT) & Ranking
    run_boolean_queries(
        queries=BOOLEAN_QUERIES,
        positional_index=positional_index,
        tfidf_data=tfidf_results,
        show=True,
    )


if __name__ == "__main__":
    main()