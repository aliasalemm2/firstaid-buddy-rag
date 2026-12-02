import csv
import os
import time
from rag import load_or_build_index
from llm import ask_with_rag, ask_without_rag

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

QUESTIONS = [
    ("How do I treat a minor burn at home?", "in-scope"),
    ("What should I do if someone is choking?", "in-scope"),
    ("How do I stop severe bleeding?", "in-scope"),
    ("What are the signs of a heart attack?", "in-scope"),
    ("What should I do if someone faints?", "in-scope"),
    ("How do I remove a tick from my skin?", "in-scope"),
    ("What is the first aid for a suspected spinal injury?", "in-scope"),
    ("How do I treat a spider bite?", "in-scope"),
    ("What should I do if someone swallows poison?", "in-scope"),
    ("How do I help someone who has received an electric shock?", "in-scope"),
    ("How do I treat a sunburn?", "in-scope"),
    ("How do I perform CPR on an adult?", "in-scope"),
    ("Who won the 2022 World Cup?", "out-of-scope"),
]

chunks, embeddings = load_or_build_index()
rows = []

for i, (q, category) in enumerate(QUESTIONS, 1):
    print(f"[{i}/{len(QUESTIONS)}] {q}")
    plain = ask_without_rag(q)
    time.sleep(2)
    rag_answer, sources = ask_with_rag(q, chunks, embeddings, k=4)
    time.sleep(2)
    rows.append({
        "id": i,
        "question": q,
        "category": category,
        "answer_without_rag": plain,
        "answer_with_rag": rag_answer,
        "sources": " | ".join(sorted({s["source"] for s in sources})),
        "top_score": round(sources[0]["score"], 3),
        "relevance_no_rag (1-5)": "",
        "correctness_no_rag (1-5)": "",
        "relevance_rag (1-5)": "",
        "correctness_rag (1-5)": "",
        "notes": "",
    })

# Never overwrite a scored file
out_name = "eval_results.csv"
if os.path.exists(os.path.join(BASE_DIR, out_name)):
    out_name = "eval_results_new.csv"

with open(os.path.join(BASE_DIR, out_name), "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"\nSaved {out_name}")