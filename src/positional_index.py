import os
import sys
import json #3shan y3ml save ll positional index as json file el ba2y yst5dmo
# import re
from pathlib import Path
from itertools import groupby

# Configure Python interpreter for Spark
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession

#Function :build_positional_index()
#INput: dataset_folder
#Output: positional index dictionary

def build_positional_index(dataset_folder):

    dataset_path = Path(dataset_folder).resolve()

    txt_files = list(dataset_path.glob("*.txt"))

    if not txt_files:
        raise ValueError("No .txt files found in dataset folder.")

    spark = None

    try:
        spark = SparkSession.builder \
            .appName("Healthcare Positional Index") \
            .master("local[1]") \
            .config("spark.python.worker.reuse", "false") \
            .getOrCreate()

        sc = spark.sparkContext
        sc.setLogLevel("ERROR")

        # Read documents
        # documents = sc.wholeTextFiles(
        #     str(dataset_path / "*.txt")
        # )
        # Read documents safely, even when folder path contains commas
        documents_data = [
                  (str(file_path), file_path.read_text(encoding="utf-8"))
                for file_path in txt_files
                        ]

        documents = sc.parallelize(documents_data)

        # Extract term positions
        def extract_positions(document):

            file_path, content = document

            doc_id = Path(file_path).stem

            tokens = content.lower().split()

            result = []

            for position, term in enumerate(tokens, start=1):
                result.append((term, (doc_id, position)))

            return result

        # Build positional index
        positional_index = documents.flatMap(extract_positions) \
            .groupByKey() \
            .mapValues(
                lambda postings: sorted(
                    postings,
                    key=lambda item: (
                        int(item[0][1:]),
                        item[1]
                    )
                )
            ) \
            .sortByKey()

        collected_index = positional_index.collect()

        index_dict = {}

        for term, postings in collected_index:

            term_dict = {}

            for doc_id, positions in groupby(
                postings,
                key=lambda item: item[0]
            ):

                term_dict[doc_id] = [
                    position for _, position in positions
                ]

        #     index_dict[term] = term_dict

        # return index_dict

         
            index_dict[term] = term_dict

        # Save positional index as json file
        project_folder = Path(__file__).resolve().parent.parent
        output_folder = project_folder / "outputs"
        output_folder.mkdir(exist_ok=True)

        output_file = output_folder / "positional_index.json"

        with open(output_file, "w", encoding="utf-8") as file:
            json.dump(index_dict, file, indent=4, ensure_ascii=False)

        print(f"\nPositional Index saved successfully at: {output_file}")

        return index_dict

    finally:
        if spark is not None:
            spark.stop()