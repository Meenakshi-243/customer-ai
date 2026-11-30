from pathlib import Path

from sentence_transformers import SentenceTransformer


# ==========================================
# LOAD EMBEDDING MODEL
# ==========================================

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ==========================================
# LOAD DOCUMENTS
# ==========================================

documents_path = Path("rag/documents")

documents = []

for file in documents_path.glob("*.txt"):

    text = file.read_text(
        encoding="utf-8"
    )

    documents.append({
        "filename": file.name,
        "text": text
    })


# ==========================================
# CREATE EMBEDDINGS
# ==========================================

texts = [
    document["text"]
    for document in documents
]

embeddings = model.encode(
    texts
)


# ==========================================
# DISPLAY RESULTS
# ==========================================

print("Documents loaded:", len(documents))

print(
    "Embedding shape:",
    embeddings.shape
)

print("Embedding creation completed.")