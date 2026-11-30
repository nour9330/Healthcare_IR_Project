import json
from pathlib import Path


def phrase_search(phrase, positional_index=None):


    if positional_index is None:

        project_folder = Path(__file__).resolve().parent.parent
        index_file = project_folder / "outputs" / "positional_index.json"

        with open(index_file, "r", encoding="utf-8") as file:
            positional_index = json.load(file)


    terms = phrase.lower().split()

    if not terms:
        return {}

    
    for term in terms:
        if term not in positional_index:
            return {}

    
    common_docs = set(positional_index[terms[0]].keys())

    for term in terms[1:]:
        common_docs = common_docs.intersection(
            set(positional_index[term].keys())
        )

    results = {}

    
    for doc_id in sorted(common_docs):

        first_positions = positional_index[terms[0]][doc_id]

        matching_positions = []

        for start_position in first_positions:

            match = True

            for i, term in enumerate(terms[1:], start=1):

                expected_position = start_position + i

                term_positions = positional_index[term].get(doc_id, [])

                if expected_position not in term_positions:
                    match = False
                    break

            if match:
                matching_positions.append(start_position)

      
        if matching_positions:

            results[doc_id] = {
                "starting_positions": matching_positions,

                "token_ranges": [
                    [pos, pos + len(terms) - 1]
                    for pos in matching_positions
                ]
            }

    return results
   
if __name__ == "__main__":
    
    all_results = {}

    for phrase in ["patient care", "medical research"]:
        result = phrase_search(phrase)

        all_results[phrase] = result

        print("Query:", phrase)
        print("Matching Documents:", list(result.keys()))
        print("Starting Positions:", {doc: data["starting_positions"] for doc, data in result.items()})
        print("Phrase Token Ranges:", {doc: data["token_ranges"] for doc, data in result.items()})
        print()

    project_folder = Path(__file__).resolve().parent.parent
    output_file = project_folder / "outputs" / "phrase_queries.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(all_results, file, indent=4, ensure_ascii=False)

    print(f"Results saved to: {output_file}")