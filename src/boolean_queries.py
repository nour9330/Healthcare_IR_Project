"""
boolean_queries.py
------------------
Boolean Queries (AND, AND NOT) & Similarity Ranking

Uses:
    - outputs/positional_index.json
    - outputs/tfidf_normalized.json
    - phrase_queries.phrase_search
#Function :run_boolean_queries
#INput: dataset_folder
#Output: boolean_queries.json
"""

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

SRC_FOLDER = Path(__file__).resolve().parent
if str(SRC_FOLDER) not in sys.path:
    sys.path.insert(0, str(SRC_FOLDER))

from phrase_queries import phrase_search


PROJECT_FOLDER = SRC_FOLDER.parent
POSITIONAL_INDEX_FILE = PROJECT_FOLDER / "outputs" / "positional_index.json"
TFIDF_FILE = PROJECT_FOLDER / "outputs" / "tfidf_normalized.json"
OUTPUT_FILE = PROJECT_FOLDER / "outputs" / "boolean_queries.json"

DEFAULT_BOOLEAN_QUERIES = [
    "patient care AND medical research",
    "patient care AND NOT medical research",
]


def run_boolean_queries(
    queries=None,
    positional_index=None,
    tfidf_data=None,
    positional_index_file=POSITIONAL_INDEX_FILE,
    tfidf_file=TFIDF_FILE,
    output_file=OUTPUT_FILE,
    show=True,
):
    """
    Evaluate Boolean phrase queries (AND, AND NOT), rank matching documents
    by cosine similarity, display the results, and save them to JSON.
    """

    def doc_sort_key(doc_id):
        digits = "".join(ch for ch in doc_id if ch.isdigit())
        return (int(digits) if digits else 0, doc_id)

    def load_json(path, label, hint):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"{label} not found at {path}. {hint}")
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)

    def parse_boolean_query(query):
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Boolean query cannot be empty.")

        parts = re.split(r"\s+(AND\s+NOT|AND)\s+", cleaned, flags=re.IGNORECASE)

        if len(parts) == 1:
            return [(None, parts[0].strip())]

        first_phrase = parts[0].strip()
        if not first_phrase:
            raise ValueError(f"Invalid Boolean query syntax: {query!r}")

        clauses = [(None, first_phrase)]

        for i in range(1, len(parts), 2):
            operator = " ".join(parts[i].upper().split())
            phrase = parts[i + 1].strip() if i + 1 < len(parts) else ""
            if not phrase:
                raise ValueError(
                    f"Missing phrase after '{operator}' in query: {query!r}"
                )
            clauses.append((operator, phrase))

        return clauses

    def build_positive_query_vector(positive_phrases, idf):
        tokens = []
        for phrase in positive_phrases:
            tokens.extend(phrase.lower().split())

        counts = Counter(tokens)
        vector = {}

        for term in dict.fromkeys(tokens):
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

        return tokens, vector, length

    def cosine_similarity(vector, normalized_tfidf, doc_id):
        return sum(
            data["normalized"] * normalized_tfidf[term][doc_id]
            for term, data in vector.items()
        )

    def evaluate_query(query, index_data, tfidf):
        clauses = parse_boolean_query(query)
        idf = tfidf["idf"]
        normalized_tfidf = tfidf["normalized_tfidf"]

        clause_results = []
        positive_phrases = []
        matched_set = set()

        for idx, (operator, phrase) in enumerate(clauses):
            phrase_matches = phrase_search(phrase, positional_index=index_data)
            phrase_docs = set(phrase_matches.keys())

            clause_results.append({
                "operator": operator,
                "phrase": phrase,
                "matched_documents": sorted(phrase_docs, key=doc_sort_key),
            })

            if idx == 0:
                matched_set = phrase_docs
                positive_phrases.append(phrase)
            elif operator == "AND":
                matched_set &= phrase_docs
                positive_phrases.append(phrase)
            elif operator == "AND NOT":
                matched_set -= phrase_docs

        matched_docs = sorted(matched_set, key=doc_sort_key)

        query_terms, query_vector, query_length = build_positive_query_vector(
            positive_phrases, idf
        )

        similarity = {
            doc_id: cosine_similarity(query_vector, normalized_tfidf, doc_id)
            for doc_id in matched_docs
        }

        ordered = sorted(
            matched_docs,
            key=lambda d: (-round(similarity[d], 12), doc_sort_key(d)),
        )

        ranking = [
            {
                "rank": position,
                "doc_id": doc_id,
                "similarity": similarity[doc_id],
            }
            for position, doc_id in enumerate(ordered, start=1)
        ]

        return {
            "query": query,
            "clauses": clause_results,
            "positive_query_terms": query_terms,
            "query_vector": query_vector,
            "query_length": query_length,
            "matched_documents": matched_docs,
            "similarity": similarity,
            "ranking": ranking,
        }

    def print_results(results):
        print("\n" + "=" * 60)
        print("BOOLEAN QUERIES & SIMILARITY RANKING")
        print("=" * 60)

        for query, res in results["queries"].items():
            print(f'\nBoolean query: "{query}"')
            print("-" * 60)

            for clause in res["clauses"]:
                prefix = f"{clause['operator']} " if clause["operator"] else ""
                docs = ", ".join(clause["matched_documents"]) or "None"
                print(f"  {prefix}\"{clause['phrase']}\" -> [{docs}]")

            if res["query_vector"]:
                print(f"\nQuery vector length = {res['query_length']:.6f}")
                print(
                    "Query term".ljust(14)
                    + "Weighted TF".rjust(13)
                    + "Query TF-IDF".rjust(14)
                    + "Normalized".rjust(12)
                )
                for term, data in res["query_vector"].items():
                    print(
                        term.ljust(14)
                        + f"{data['weighted_tf']:.4f}".rjust(13)
                        + f"{data['tfidf']:.4f}".rjust(14)
                        + f"{data['normalized']:.4f}".rjust(12)
                    )

            if not res["matched_documents"]:
                print("\nNo documents matched this Boolean query.")
                continue

            print("\nMatched document".ljust(20) + "Similarity".rjust(10))
            for item in res["ranking"]:
                print(
                    item["doc_id"].ljust(19)
                    + f"{item['similarity']:.4f}".rjust(10)
                )

            order = " > ".join(item["doc_id"] for item in res["ranking"])
            print(f"\nRanking (highest similarity first): {order}")

    # 1. Validate / load inputs
    if queries is None:
        queries = DEFAULT_BOOLEAN_QUERIES
    if isinstance(queries, str):
        queries = [queries]
    queries = [q.strip() for q in queries if isinstance(q, str) and q.strip()]
    if not queries:
        raise ValueError("At least one non-empty Boolean query is required.")

    if positional_index is None:
        positional_index = load_json(
            positional_index_file,
            "Positional index",
            "Run positional_index.py first.",
        )

    if tfidf_data is None:
        tfidf_data = load_json(
            tfidf_file,
            "TF-IDF results",
            "Run tfidf_normalization.py first.",
        )

    # 2. Evaluate all Boolean queries
    results = {
        "N": tfidf_data["N"],
        "doc_ids": sorted(tfidf_data["doc_ids"], key=doc_sort_key),
        "queries": {},
    }

    for query in queries:
        results["queries"][query] = evaluate_query(
            query, positional_index, tfidf_data
        )

    # 3. Save & display
    if output_file is not None:
        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as file:
            json.dump(results, file, indent=4, ensure_ascii=False)

    if show:
        print_results(results)

    if output_file is not None:
        print(f"\nBoolean query results saved successfully at: {output_file}")

    return results


if __name__ == "__main__":
    run_boolean_queries()