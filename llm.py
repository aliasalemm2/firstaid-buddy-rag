import os
from dotenv import load_dotenv
from groq import Groq
from rag import retrieve, load_or_build_index

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "openai/gpt-oss-20b"

SYSTEM_RAG = (
    "You are FirstAid Buddy, a first aid assistant. Answer ONLY using the "
    "context provided. If the context does not contain the answer, say you "
    "don't have enough information. Give clear numbered steps when relevant. "
    "Always remind the user to call emergency services for serious cases."
)

SYSTEM_PLAIN = "You are a helpful first aid assistant."


def _chat(system_prompt, user_prompt):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_completion_tokens=2048,
        reasoning_effort="low",
    )
    text = response.choices[0].message.content
    return text.strip() if text else "[Empty response from model]"


def ask_without_rag(question):
    return _chat(SYSTEM_PLAIN, question)


def ask_with_rag(question, chunks, embeddings, k=4):
    results = retrieve(question, chunks, embeddings, k=k)
    context = "\n\n".join(
        f"[Source: {r['source']}]\n{r['text']}" for r in results
    )
    prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    answer = _chat(SYSTEM_RAG, prompt)
    return answer, results


if __name__ == "__main__":
    chunks, embeddings = load_or_build_index()
    q = "What should I do if someone is choking?"

    print("=== WITHOUT RAG ===")
    print(ask_without_rag(q))

    print("\n=== WITH RAG ===")
    answer, sources = ask_with_rag(q, chunks, embeddings)
    print(answer)
    print("\nSources:", {s["source"] for s in sources})