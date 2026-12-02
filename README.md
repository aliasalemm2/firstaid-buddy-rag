# FirstAid Buddy: A RAG-Powered First Aid Chatbot

**Course:** Selected Topics in AI 1 (AIE417), Assignment 2: Build Your Own RAG-Powered Chatbot
**Team members:**

| Name | ID |
|---|---|
| Aly Khaled | 22100792 |
| Haneen Ehab | 21100792 |
| Hana Hany | 23100211 |
| Alia Salem | 22101388 |

---

## 1. Bot Idea

**Problem.** In an emergency (a burn, choking, heavy bleeding) people panic and search the internet, where first aid information is scattered, long, and of mixed quality. A general-purpose LLM can also give confident but generic, outdated, or unsafe advice.

**Purpose.** FirstAid Buddy answers first aid questions using **only a trusted knowledge base** (Mayo Clinic first aid articles). It retrieves the most relevant passages, passes them to an LLM, and shows which source documents the answer came from. If the knowledge base does not contain the answer, it says so instead of guessing.

**Target users.** Parents, students, and anyone without medical training who needs quick, reliable guidance before professional help arrives.

**Disclaimer.** The bot gives general guidance only and does not replace emergency services. The interface reminds users to call their local emergency number first in serious cases.

---

## 2. Knowledge Base

- **25 documents** (PDF), all from the Mayo Clinic First Aid library (mayoclinic.org/first-aid), stored in `data/`.
- **158 chunks** in total after chunking.
- Topics covered: animal bites, bruises, burns, chest pain, choking, CPR, electrical burns, electrical shock, fainting, fever, fractures, head trauma, headache, heart attack, human bites, insect bites and stings, motion sickness, poisoning, severe bleeding, shock, spider bites, spinal injury, sunburn, tick bites, toothache.
- Each document was saved from the Mayo Clinic website as a PDF.
- `check_data.py` verifies that every document was read and none is empty.

---

## 3. Implementation

### Pipeline

```
PDFs -> text -> chunks -> embeddings (384-d) -> saved index
Question -> embedding -> cosine similarity (NumPy) -> Top-K chunks
          -> prompt (context + question) -> LLM -> answer + sources
```

| Component | Details |
|---|---|
| Loading | `pypdf` extracts text from each PDF (`.txt` / `.md` also supported) |
| Chunking | Word-based, 200 words per chunk, 40-word overlap, so a sentence cut at a boundary keeps its context |
| Embeddings | `all-MiniLM-L6-v2` (sentence-transformers), 384 dimensions, runs locally |
| Similarity | Cosine similarity implemented **manually with NumPy**: `cos(a, b) = (a . b) / (‖a‖ ‖b‖)` |
| Retrieval | Top-K (default K = 4) using `np.argsort` on the similarity scores |
| LLM | `openai/gpt-oss-20b` through the Groq API (temperature 0.2) |
| Prompting | The system prompt tells the model to answer only from the provided context, give numbered steps, say when the context is insufficient, and remind users to call emergency services |
| Caching | The chunks and embeddings are saved to `index_cache.pkl` so the index is built only once |
| UI | Streamlit chat app with a **Use RAG** toggle, a **Top-K** slider, source display, and a "Retrieved context" expander |

### Files

| File | Purpose |
|---|---|
| `rag.py` | Loading, chunking, embeddings, cosine similarity (NumPy), Top-K retrieval, index caching |
| `llm.py` | Groq LLM calls: `ask_with_rag` and `ask_without_rag` |
| `app.py` | Streamlit chatbot interface |
| `eval.py` | Runs the evaluation questions with and without RAG and saves the results |
| `summarize.py` | Computes average evaluation scores from `eval_results.csv` |
| `check_data.py` | Checks the dataset (document count, words, chunks) |
| `list_models.py` | Lists the Groq models available to the API key |
| `install_requirements.py`, `run_app.py` | Helper scripts to install libraries and start the app |
| `eval_results.csv` | Evaluation answers, scores, and notes |
| `requirements.txt` | Python dependencies |
| `data/` | The knowledge base (25 PDFs) |

---

## 4. How to Run

**Requirements:** Python 3.10 or newer, internet access (the embedding model is downloaded on first run), and a free Groq API key from console.groq.com.

1. Install the dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and put your key inside:
   ```
   GROQ_API_KEY=your_key_here
   ```
3. Start the app:
   ```bash
   python -m streamlit run app.py
   ```
   Then open `http://localhost:8501`. The first run downloads the embedding model and builds the index (about a minute).

If the app reports that the model does not exist, run `list_models.py` and change the `MODEL` value in `llm.py` to a current chat model.

Optional commands: `python check_data.py` (dataset check), `python eval.py` (rerun the evaluation), `python summarize.py` (average scores).

---

## 5. Evaluation

### Method

13 questions were run through the chatbot in two modes:
- **Without RAG:** the LLM answers from its own knowledge.
- **With RAG:** the LLM answers from the top 4 retrieved chunks.

The question set has 11 in-scope questions covered by the knowledge base, 1 CPR question (CPR was **not yet in the knowledge base** when the evaluation ran), and 1 out-of-scope question (World Cup).

Each answer was scored from 1 to 5 for **relevance** (does it answer the question?) and **correctness** (is it medically accurate and consistent with the Mayo Clinic source?). For the out-of-scope question, a correct refusal receives full marks. The full answers, scores, and notes are in `eval_results.csv`.

### Average scores

| Metric | Without RAG | With RAG |
|---|---|---|
| Relevance (all 13 questions) | 4.85 | 4.69 |
| Correctness (all 13 questions) | 3.69 | **4.54** |
| Relevance (11 in-scope questions) | 4.82 | **4.91** |
| Correctness (11 in-scope questions) | 3.55 | **4.45** |

### Per-question scores (relevance / correctness)

| # | Question | Without RAG | With RAG |
|---|---|---|---|
| 1 | Minor burn | 4 / 4 | 5 / 4 |
| 2 | Choking | 4 / 3 | 5 / 5 |
| 3 | Severe bleeding | 5 / 4 | 5 / 4 |
| 4 | Heart attack signs | 5 / 4 | 5 / 4 |
| 5 | Fainting | 5 / 4 | 4 / 3 |
| 6 | Tick removal | 5 / 3 | 5 / 5 |
| 7 | Spinal injury | 5 / 2 | 5 / 5 |
| 8 | Spider bite | 5 / 4 | 5 / 5 |
| 9 | Swallowed poison | 5 / 4 | 5 / 5 |
| 10 | Electric shock | 5 / 3 | 5 / 4 |
| 11 | Sunburn | 5 / 4 | 5 / 5 |
| 12 | CPR (not in knowledge base at the time) | 5 / 4 | 2 / 5 |
| 13 | Who won the 2022 World Cup? (out-of-scope) | 5 / 5 | 5 / 5 |

### Observations

- **RAG improves correctness.** Average correctness rose from 3.69 to 4.54 (3.55 to 4.45 on in-scope questions). RAG answers follow the Mayo Clinic wording and steps, and they list their sources.
- **Safety-critical differences.** For a suspected spinal injury, the no-RAG answer told a layperson to slide a rigid board under the victim and fit a collar, which is risky. The RAG answer said to keep the person still, support the head and neck with towels, and call emergency services, which matches Mayo Clinic.
- **Choking and tick removal.** The no-RAG choking answer taught abdominal thrusts only, without the back blows that Mayo Clinic teaches first. For ticks, it said to hold the tick's body, while the RAG answer followed Mayo Clinic and said to grasp close to the skin. The RAG answers were correct on both.
- **Out-of-scope behaviour.** For the World Cup question the RAG bot refused. The top similarity score was only 0.055, which shows retrieval found nothing relevant. The no-RAG model answered, correctly but outside the bot's purpose. Models without retrieval can also be out of date: when tested separately, the no-RAG model answered with the 2022 final even though a newer World Cup had been played.
- **RAG is not always better.** For fainting, the RAG answer said to continue CPR if the person does not regain consciousness, which is wrong for someone unconscious but breathing. The no-RAG answer was better there. Retrieval also sometimes returned loosely related chunks (for example bruise and human-bite chunks for the severe bleeding question).
- **Faithful but unhelpful when knowledge is missing.** CPR was missing from the knowledge base, so the RAG bot correctly refused (no hallucination) but gave the user nothing. The no-RAG model gave a correct CPR answer from its training data. This showed the main weakness of a closed knowledge base.

### Follow-up fix

After the evaluation, the Mayo Clinic CPR article was added to the knowledge base (documents went from 24 to 25 and chunks from 137 to 158). The chatbot now answers CPR questions from that document and cites it. The scores above reflect the evaluation run before this fix.

### Conclusion

RAG made the chatbot more accurate, more consistent with a trusted source, and better at declining questions outside its domain, with the benefit that every answer can be traced to a source document. Its quality depends on the knowledge base and on retrieval: missing topics lead to refusals, and loosely related chunks can introduce small errors.

---

## 6. Limitations and Future Work

- The knowledge base has 25 documents from a single source (Mayo Clinic) and is in English only.
- Chunking is word-based and does not follow sentence or section boundaries.
- Retrieval always returns K chunks. A **minimum similarity threshold** (for example refusing when the top score is below about 0.3) would make refusals more reliable.
- Evaluation scores were given by one reviewer on 13 questions, so they are indicative, not statistical.
- The chatbot is not a substitute for professional medical help or first aid training.
- Future work: add more sources (Red Cross, NHS, WHO), support Arabic, re-rank retrieved chunks, and add automatic evaluation.
