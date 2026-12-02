import os
import glob
import pickle
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CACHE_FILE = os.path.join(BASE_DIR, "index_cache.pkl")
embedder = SentenceTransformer("all-MiniLM-L6-v2")


# 1) Load documents
def load_documents(data_dir=DATA_DIR):
    docs = []
    for path in glob.glob(os.path.join(data_dir, "*")):
        lower = path.lower()
        if lower.endswith(".pdf"):
            reader = PdfReader(path)
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        elif lower.endswith((".txt", ".md")):
            with open(path, encoding="utf-8") as f:
                text = f.read()
        else:
            continue
        docs.append({"source": os.path.basename(path), "text": text})
    return docs


# 2) Chunking (word-based with overlap)
def chunk_text(text, chunk_size=200, overlap=40):
    words = text.split()
    step = chunk_size - overlap
    chunks = []
    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk:
            chunks.append(chunk)
        if i + chunk_size >= len(words):
            break
    return chunks


# 3) Build the index (chunks + embeddings)
def build_index(data_dir=DATA_DIR):
    chunks = []
    for doc in load_documents(data_dir):
        for c in chunk_text(doc["text"]):
            chunks.append({"source": doc["source"], "text": c})
    texts = [c["text"] for c in chunks]
    embeddings = embedder.encode(texts, show_progress_bar=True)
    return chunks, np.array(embeddings)


# 4) Cosine similarity with NumPy
def cosine_similarity(query_vec, matrix):
    # cos(a, b) = (a . b) / (||a|| * ||b||)
    dot = matrix @ query_vec
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_vec)
    return dot / (norms + 1e-10)


# 5) Top-K retrieval
def retrieve(query, chunks, embeddings, k=4):
    q_vec = embedder.encode([query])[0]
    scores = cosine_similarity(q_vec, embeddings)
    top_idx = np.argsort(scores)[::-1][:k]
    return [{**chunks[i], "score": float(scores[i])} for i in top_idx]


# 6) Cache the index so it is built only once
def load_or_build_index(data_dir=DATA_DIR, force_rebuild=False):
    if os.path.exists(CACHE_FILE) and not force_rebuild:
        with open(CACHE_FILE, "rb") as f:
            return pickle.load(f)
    chunks, embeddings = build_index(data_dir)
    with open(CACHE_FILE, "wb") as f:
        pickle.dump((chunks, embeddings), f)
    return chunks, embeddings


if __name__ == "__main__":
    chunks, embeddings = build_index()
    print(f"{len(chunks)} chunks, embedding shape: {embeddings.shape}")
    for r in retrieve("How do I treat a burn?", chunks, embeddings):
        print(round(r["score"], 3), r["source"], "|", r["text"][:100])