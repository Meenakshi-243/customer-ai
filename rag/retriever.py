from pathlib import Path
import json

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


INDEX_PATH = Path("rag/data/faiss.index")
METADATA_PATH = Path("rag/data/metadata.json")


# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


# Load FAISS index
index = faiss.read_index(str(INDEX_PATH))


# Load document metadata
with open(METADATA_PATH, "r", encoding="utf-8") as f:
    documents = json.load(f)


def retrieve_documents(question, k=3):
    """
    Retrieve the top-k unique source documents
    relevant to the question.
    """

    question_embedding = model.encode(
        [question],
        convert_to_numpy=True
    ).astype("float32")

    # Normalize for cosine-similarity-style search
    faiss.normalize_L2(question_embedding)

    # Retrieve extra candidates because some results
    # may belong to the same source file.
    search_k = max(k * 3, 10)

    scores, indices = index.search(
        question_embedding,
        search_k
    )

    results = []
    seen_files = set()

    for score, index_number in zip(scores[0], indices[0]):

        if index_number == -1:
            continue

        document = documents[index_number]
        filename = document["filename"]

        # Don't return multiple chunks
        # from the same source document.
        if filename in seen_files:
            continue

        seen_files.add(filename)

        results.append({
            "filename": filename,
            "text": document["text"],
            "distance": float(score)
        })

        if len(results) == k:
            break

    return results


if __name__ == "__main__":

    question = input(
        "\nAsk a question about customer marketing: "
    )

    results = retrieve_documents(question)

    print("\nRetrieved Documents:\n")

    for result in results:
        print("File:", result["filename"])
        print("Similarity Score:", result["distance"])
        print(result["text"])
        print("-" * 50)