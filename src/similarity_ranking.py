"""
similarity_ranking.py
---------------------
Member 5 - Query-Document Similarity & Ranking (Project requirement #7)

For each phrase query:
    1. Identify the matching documents (exact, contiguous phrase match
       using the positional index).
    2. Build the query vector (Weighted TF x IDF) and L2-normalize it.
    3. Compute the similarity between the query and every matching document
       (dot product of the normalized query vector and the normalized
       document vector = cosine similarity).
    4. Rank the matching documents (highest similarity first).

Inputs  (produced by the previous members - nothing is hard-coded):
    outputs/positional_index.json   (Member 1)
    outputs/tfidf_normalized.json   (Member 3)

Output  (consumed by the next member):
    outputs/similarity_ranking.json

Structure of similarity_ranking.json:
{
    "N": 10,
    "doc_ids": ["d1", ..., "d10"],
    "queries": {
        "patient care": {
            "query": "patient care",
            "query_terms": ["patient", "care"],
            "query_vector": {
                "patient": {"query_tf": 1, "weighted_tf": 1.0, "idf": 0.0458,
                            "tfidf": 0.0458, "normalized": 0.1142},
                ...
            },
            "query_length": 0.400562,
            "matched_documents": ["d1", "d5", "d6"],
            "similarity": {"d1": 1.0, "d5": 0.5473, "d6": 0.2253},
            "ranking": [
                {"rank": 1, "doc_id": "d1", "similarity": 1.0},
                ...
            ]
        }
    }
}

Usage from main.py:
    from similarity_ranking import run_similarity_ranking
    results = run_similarity_ranking(["patient care", "medical research"])
"""

import json
import math
from collections import Counter
from pathlib import Path


PROJECT_FOLDER = Path(__file__).resolve().parent.parent
POSITIONAL_INDEX_FILE = PROJECT_FOLDER / "outputs" / "positional_index.json"
TFIDF_FILE = PROJECT_FOLDER / "outputs" / "tfidf_normalized.json"
OUTPUT_FILE = PROJECT_FOLDER / "outputs" / "similarity_ranking.json"

# Assigned phrase queries of the Healthcare version (used only as a default).
DEFAULT_QUERIES = ["patient care", "medical research"]


def run_similarity_ranking(
    queries=None,
    tfidf_data=None,
    positional_index=None,
    tfidf_file=TFIDF_FILE,
    positional_index_file=POSITIONAL_INDEX_FILE,
    output_file=OUTPUT_FILE,
    show=True,
):
    """
    Full pipeline for Member 5: phrase matching, query vector, similarity,
    ranking, display and saving to JSON.

    Works with ANY dataset: everything is read from the JSON files produced
    by the previous members (or from dictionaries passed directly), so if
    the dataset changes and the earlier steps are re-run, this function
    adapts automatically (no document, term or N is hard-coded).

    Args:
        queries              : list of phrase queries (str) or a single str.
                               Default: the assigned Healthcare phrases.
        tfidf_data           : dict in the format of tfidf_normalized.json.
                               If None, it is loaded from `tfidf_file`.
        positional_index     : dict {term: {doc_id: [positions]}}.
                               If None, it is loaded from
                               `positional_index_file`.
        tfidf_file           : path of tfidf_normalized.json.
        positional_index_file: path of positional_index.json.
        output_file          : where similarity_ranking.json is saved.
                               Use None to skip saving.
        show                 : print the results if True.

    Returns:
        dict with the full results (the same content saved in the JSON).
    """

    # ------------------------------------------------------------------
    # Helpers (kept inside so the whole logic lives in ONE function)
    # ------------------------------------------------------------------

    def load_json(path, label, hint):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"{label} not found at {path}. {hint}"
            )
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)

    def doc_sort_key(doc_id):
        digits = "".join(ch for ch in doc_id if ch.isdigit())
        return (int(digits) if digits else 0, doc_id)

    def tokenize(text):
        # Same tokenization used for the dataset: lowercase + whitespace.
        return text.lower().split()

    def find_phrase(tokens):
        """
        Exact contiguous phrase match using the positional index.
        Returns the set of document IDs that contain the exact phrase.
        """
        if not tokens:
            return set()

        # A missing term means the phrase cannot match anywhere.
        if any(token not in positional_index for token in tokens):
            return set()

        # Only documents that contain ALL the phrase terms can match.
        candidate_docs = set(positional_index[tokens[0]])
        for token in tokens[1:]:
            candidate_docs &= set(positional_index[token])

        return {
            doc_id for doc_id in candidate_docs
            if any(
                all(
                    (start + offset) in positional_index[token][doc_id]
                    for offset, token in enumerate(tokens[1:], start=1)
                )
                for start in positional_index[tokens[0]][doc_id]
            )
        }

    def build_query_vector(tokens):
        """
        Query term weights use the same rule as the documents:
        weighted TF = 1 + log10(TF), times the collection IDF,
        then the vector is L2-normalized.
        Terms that are not in the collection have no IDF and are ignored.
        """
        counts = Counter(tokens)
        vector = {}

        for term in dict.fromkeys(tokens):          # keep query order
            if term not in idf:
                continue
            weighted = 1 + math.log10(counts[term])
            vector[term] = {
                "query_tf": counts[term],
                "weighted_tf": weighted,
                "idf": idf[term],
                "tfidf": weighted * idf[term],
            }

        length = math.sqrt(sum(v["tfidf"] ** 2 for v in vector.values()))

        for data in vector.values():
            data["normalized"] = data["tfidf"] / length if length > 0 else 0.0

        return vector, length

    def cosine_similarity(vector, doc_id):
        """Dot product: normalized query vector x normalized document vector."""
        return sum(
            data["normalized"] * normalized_tfidf[term][doc_id]
            for term, data in vector.items()
        )

    def print_results(results):
        print("\n" + "=" * 60)
        print("MEMBER 5 - QUERY-DOCUMENT SIMILARITY & RANKING")
        print("=" * 60)

        for query, res in results["queries"].items():
            print(f"\nPhrase query: \"{query}\"")
            print("-" * 60)

            if not res["query_vector"]:
                print("No query term exists in the collection.")
                continue

            print(f"Query vector length = {res['query_length']:.6f}")
            print("Query term".ljust(14) + "Weighted TF".rjust(13)
                  + "Query TF-IDF".rjust(14) + "Normalized".rjust(12))
            for term, data in res["query_vector"].items():
                print(term.ljust(14)
                      + f"{data['weighted_tf']:.4f}".rjust(13)
                      + f"{data['tfidf']:.4f}".rjust(14)
                      + f"{data['normalized']:.4f}".rjust(12))

            if not res["matched_documents"]:
                print("\nNo document contains this exact phrase.")
                continue

            print("\nMatched document".ljust(20) + "Similarity".rjust(10))
            for doc_id in res["matched_documents"]:
                print(doc_id.ljust(19)
                      + f"{res['similarity'][doc_id]:.4f}".rjust(10))

            order = " > ".join(item["doc_id"] for item in res["ranking"])
            print(f"\nRanking (highest similarity first): {order}")

    # ------------------------------------------------------------------
    # 1. Load / validate inputs
    # ------------------------------------------------------------------

    if queries is None:
        queries = DEFAULT_QUERIES
    if isinstance(queries, str):
        queries = [queries]
    queries = [q.strip() for q in queries if isinstance(q, str) and q.strip()]
    if not queries:
        raise ValueError("At least one non-empty phrase query is required.")

    if tfidf_data is None:
        tfidf_data = load_json(
            tfidf_file, "TF-IDF results",
            "Run tfidf_normalization.py first."
        )
    if positional_index is None:
        positional_index = load_json(
            positional_index_file, "Positional index",
            "Run positional_index.py first."
        )

    for key in ("N", "doc_ids", "idf", "normalized_tfidf"):
        if key not in tfidf_data:
            raise KeyError(f"TF-IDF data is missing the key '{key}'.")

    doc_ids = sorted(tfidf_data["doc_ids"], key=doc_sort_key)
    idf = tfidf_data["idf"]
    normalized_tfidf = tfidf_data["normalized_tfidf"]

    if not doc_ids or not idf:
        raise ValueError("TF-IDF data has no documents or no terms.")

    # ------------------------------------------------------------------
    # 2. Process every query
    # ------------------------------------------------------------------

    results = {
        "N": tfidf_data["N"],
        "doc_ids": doc_ids,
        "queries": {},
    }

    for query in queries:
        tokens = tokenize(query)

        # Step 1: matching documents (exact phrase)
        matched = sorted(find_phrase(tokens), key=doc_sort_key)

        # Step 2: query vector
        vector, length = build_query_vector(tokens)

        # Step 3: similarity with each matching document
        similarity = {
            doc_id: cosine_similarity(vector, doc_id) for doc_id in matched
        }

        # Step 4: ranking (highest first, ties broken by document number)
        ordered = sorted(
            matched, key=lambda d: (-round(similarity[d], 12), doc_sort_key(d))
        )
        ranking = [
            {"rank": position, "doc_id": doc_id,
             "similarity": similarity[doc_id]}
            for position, doc_id in enumerate(ordered, start=1)
        ]

        results["queries"][query] = {
            "query": query,
            "query_terms": tokens,
            "query_vector": vector,
            "query_length": length,
            "matched_documents": matched,
            "similarity": similarity,
            "ranking": ranking,
        }

    # ------------------------------------------------------------------
    # 3. Save + display
    # ------------------------------------------------------------------

    if output_file is not None:
        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as file:
            json.dump(results, file, indent=4, ensure_ascii=False)

    if show:
        print_results(results)

    if output_file is not None:
        print(f"\nSimilarity & ranking results saved successfully at: "
              f"{output_file}")

    return results


if __name__ == "__main__":
    run_similarity_ranking()