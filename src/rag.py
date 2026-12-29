import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types


# Allow running either directly (`python src/rag.py`) or imported (`from src.rag import ...`)
try:
    from src.vectorstore import search
except ImportError:
    from vectorstore import search

# Load GEMINI_API_KEY from .env into environment variables
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    try:
        import streamlit as st
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
client = genai.Client(api_key=api_key)

# Try fast/free-tier models in order; if one hits a temporary 503 spike, fall back to the next
MODELS = ["gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash"]

# System instruction sets strict rules so Gemini does not make things up (anti-hallucination)
SYSTEM_PROMPT = """You are a helpful document assistant.
Answer the user's question using ONLY the provided context passages.
Every time you state a fact, cite the source in square brackets like [filename.pdf, page 3].
If the answer is not in the provided context, reply exactly:
"Not found in the uploaded documents."
Do not guess or use outside knowledge."""


def format_context(matches):
    """Turn retrieved chunks into labeled text blocks so Gemini knows each source & page."""
    blocks = []
    for m in matches:
        blocks.append(f"[Source: {m['source']}, page {m['page']}]\n{m['text']}")
    return "\n\n---\n\n".join(blocks)


def generate_answer(prompt, system_instruction=SYSTEM_PROMPT):
    """Send prompt to Gemini, falling back across models and retrying on temporary 503 spikes."""
    last_error = None
    for attempt in range(3):  # retry up to 3 rounds if Google's servers are temporarily busy
        for model_name in MODELS:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                    ),
                )
                return response.text
            except Exception as e:
                last_error = e
                continue
        time.sleep(5)  # wait 5 seconds before trying the model list again

    raise RuntimeError(f"All Gemini models failed. Last error: {last_error}")

def answer_question(question, k=4):
    """Full RAG pipeline: retrieve top chunks -> ask Gemini -> return answer + sources."""
    # 1. Retrieve relevant chunks from ChromaDB (already indexed in Day 1)
    matches = search(question, k=k)
    if not matches:
        return {"answer": "No documents are indexed yet.", "sources": []}

    # 2. Build the prompt combining retrieved context and the user's question
    context = format_context(matches)
    prompt = f"Context:\n{context}\n\nQuestion: {question}"

    # 3. Generate grounded answer with citations
    answer = generate_answer(prompt)
    return {"answer": answer, "sources": matches}


if __name__ == "__main__":
    print("RAG Chat ready! Ask about your PDFs (or test with an unrelated question!).\n")
    while True:
        q = input("Ask a question (or 'quit'): ").strip()
        if q.lower() in ("quit", "exit", "q"):
            break
        if not q:
            continue

        result = answer_question(q)
        print("\nAnswer:\n" + result["answer"])
        print("\nSources checked:")
        for s in result["sources"]:
            print(f"  - [{s['source']}, page {s['page']}] (dist={s['distance']})")
        print()