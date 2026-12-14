from src.loader import load_folder
from src.chunker import chunk_pages
from src.vectorstore import add_chunks, search

# 1. Load every PDF from data/ page by page
print("Loading PDFs...")
pages = load_folder("data")

# 2. Split pages into overlapping 800-char chunks (keeping page + file metadata)
chunks = chunk_pages(pages)
print(f"Created {len(chunks)} chunks from {len(pages)} pages.")

# 3. Convert chunks to vectors and store them in ChromaDB
print("Indexing chunks in ChromaDB...")
add_chunks(chunks)
print("Ready!\n")

# 4. Ask questions in a loop until you type 'quit'
while True:
    question = input("Ask a question (or 'quit'): ").strip()
    if question.lower() in ("quit", "exit", "q"):
        break
    if not question:
        continue

    # Find top 3 closest chunks by meaning
    matches = search(question, k=3)
    print("\n--- Top Matches ---")
    for i, m in enumerate(matches, start=1):
        print(f"{i}. [{m['source']}, page {m['page']}] (distance: {m['distance']})")
        print(f"   {m['text'][:250]}...\n")