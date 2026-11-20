import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from positional_index import build_positional_index

project_folder = Path(__file__).resolve().parent.parent
dataset_folder = project_folder / "dataset"

index = build_positional_index(dataset_folder)

print("\nPositional Index Test")
print("-" * 40)

for term, postings in index.items():
    print(f"{term}: {postings}")

print("\nTotal unique terms:", len(index))
print("Test completed successfully!")