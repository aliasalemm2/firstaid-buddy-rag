from rag import load_documents, chunk_text

docs = load_documents()
total_chunks = 0
for d in docs:
    n_words = len(d["text"].split())
    n_chunks = len(chunk_text(d["text"]))
    total_chunks += n_chunks
    flag = "  <-- EMPTY, check this file" if n_words < 50 else ""
    print(f"{d['source']:60} {n_words:6} words {n_chunks:4} chunks{flag}")

print(f"\nTotal documents: {len(docs)}")
print(f"Total chunks: {total_chunks}")