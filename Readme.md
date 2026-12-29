# 📄 DocChat RAG — Chat with Your PDFs (with Citations & Evaluation)

A Retrieval-Augmented Generation (RAG) web app built **from scratch** (without LangChain abstractions) in Python, ChromaDB, Sentence-Transformers, Gemini, and Streamlit. Upload multiple PDFs, ask questions in natural language, and inspect exact `[filename, page]` citations with source text.

>> 🚀 **Live Demo:** https://amrit-doc-chat.streamlit.app/

---

## ✨ Features
- **Multi-PDF Support:** Upload and query across multiple PDFs simultaneously.
- **Page-Level Citations & Source Inspection:** Every answer cites `[filename, page X]`, with expandable source chunks showing the exact retrieved text.
- **Anti-Hallucination Guardrails:** Strictly grounded prompts instruct the model to reply *"Not found in the uploaded documents."* when answers aren't in the context.
- **Resilient LLM Fallback:** Automatically falls back across Gemini Flash models with retry handling on temporary `503` demand spikes.
- **Automated Evaluation Suite:** Measures retrieval hit rate and LLM-as-a-Judge answer faithfulness on an evaluation dataset (`evaluate.py`).

---

## 🏗️ Architecture

```text
INDEXING PIPELINE
PDFs ──► pypdf (page-by-page) ──► Overlapping Chunker (800 chars, 150 overlap)
                                        │
                                        ▼
                            all-MiniLM-L6-v2 Embeddings ──► ChromaDB (Persistent)

QUERY PIPELINE
Question ──► all-MiniLM-L6-v2 ──► Top-k Vector Search (ChromaDB)
                                        │
                                        ▼
                            Prompt + Retrieved Context ──► Gemini API ──► Cited Answer + Sources
```

---

## 📊 Evaluation Results
Evaluated on a 10-question test suite (`evaluation_question.json`) covering 2 multi-page technical PDFs (89 pages total, 162 chunks), including 2 out-of-scope "trap" questions to test hallucination resistance:

| Metric | Score | Notes |
|---|---|---|
| **Retrieval Hit Rate (@k=4)** | **87.5% (7/8)** | Expected `(source, page)` found in top-4 retrieved chunks |
| **Answer Accuracy / Faithfulness** | **90.0% (9/10)** | Graded by LLM-as-a-Judge against ground truth + refusal checks |

---

## 🛠️ Tech Stack
- **Language:** Python 3.13
- **PDF Parsing:** `pypdf`
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (local, free)
- **Vector Database:** `chromadb` (persistent local storage)
- **LLM:** Google Gemini (`google-genai` SDK — `gemini-3.5-flash-lite` / `gemini-3.6-flash` / `gemini-3.8-flash`)
- **Frontend:** Streamlit

---

## 🚀 Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/amrit-labs/rag-document-QA.git
cd rag-document-QA

# 2. Create virtual environment & install dependencies
python -m venv venv
venv\Scripts\activate        # On Mac/Linux: source venv/bin/activate
pip install -r requirements.txt

# 3. Configure API key
cp .env.example .env         # Add your GEMINI_API_KEY inside .env

# 4. Launch the web app
streamlit run app.py
```

Run the evaluation suite:
```bash
python evaluate.py
```

---

## ⚠️ Known Limitations & Future Improvements
- **Scanned PDFs:** `pypdf` extracts embedded text only; scanned image PDFs would require an OCR step (e.g., Tesseract).
- **Fixed-size character chunking:** Can occasionally split sentences/code blocks awkwardly across page boundaries (observed on the 1/8 retrieval miss); sentence-aware chunking + hybrid BM25 search would improve recall further.