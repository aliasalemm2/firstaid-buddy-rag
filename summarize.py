import csv
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FILE = os.path.join(BASE_DIR, "eval_results.csv")

cols = [
    "relevance_no_rag (1-5)",
    "correctness_no_rag (1-5)",
    "relevance_rag (1-5)",
    "correctness_rag (1-5)",
]
totals = {c: [] for c in cols}

with open(FILE, encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        for c in cols:
            if row[c].strip():
                totals[c].append(float(row[c]))

for c in cols:
    vals = totals[c]
    avg = sum(vals) / len(vals) if vals else 0
    print(f"{c:28} average: {avg:.2f}  (n={len(vals)})")