from pathlib import Path
import json

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


DOCUMENTS_PATH = Path("rag/documents")
DATA_PATH = Path("rag/data")

INDEX_PATH = DATA_PATH / "faiss.index"
METADATA_PATH = DATA_PATH / "metadata.json"

DATA_PATH.mkdir(parents=True, exist_ok=True)

model = SentenceTransformer("all-MiniLM-L6-v2")


def load_documents():
    documents = []

    for file in DOCUMENTS_PATH.glob("*.txt"):

        text = file.read_text(encoding="utf-8")

        # Split document into smaller chunks
        chunks = [
            chunk.strip()
            for chunk in text.split("\n\n")
            if chunk.strip()
        ]

        for chunk in chunks:
            documents.append({
                "filename": file.name,
                "text": chunk
            })

    return documents


def create_vector_store():

    documents = load_documents()

    texts = [
        document["text"]
        for document in documents
    ]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True
    ).astype("float32")

    # Normalize embeddings for cosine similarity
    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(
        embeddings.shape[1]
    )

    index.add(embeddings)

    faiss.write_index(
        index,
        str(INDEX_PATH)
    )

    with open(
        METADATA_PATH,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            documents,
            f,
            indent=2,
            ensure_ascii=False
        )

    print(f"Created {len(documents)} document chunks.")
    print("Vector store created successfully.")


if __name__ == "__main__":
    create_vector_store()