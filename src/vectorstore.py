import chromadb
from sentence_transformers import SentenceTransformer

# Load local embedding model (free; turns text into a 384-number vector of meaning)
model = SentenceTransformer("all-MiniLM-L6-v2")

# PersistentClient saves vectors to disk ("chroma_db/") so they aren't lost on restart
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_or_create_collection(name="docs")


def add_chunks(chunks):
    """Embed chunks and store them in ChromaDB."""
    if not chunks:
        return  # nothing to save

    # ChromaDB needs 4 aligned lists: unique id, text, citation info, and vector
    ids = [c["id"] for c in chunks]
    texts = [c["text"] for c in chunks]
    metadatas = [{"source": c["source"], "page": c["page"]} for c in chunks]

    # Convert texts -> vectors, then .tolist() changes NumPy array into a Python list
    embeddings = model.encode(texts).tolist()

    # upsert = update if id exists, insert if new (safe if you run indexing twice)
    collection.upsert(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)


def search(question, k=3):
    """Find the top k chunks closest in meaning to the question."""
    if collection.count() == 0:
        return []  # don't search an empty database

    # Embed the question with the SAME model so it can be compared to the chunks
    q_vector = model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[q_vector],           # Chroma expects a list of queries
        n_results=min(k, collection.count()),  # don't ask for more chunks than exist
    )

    # Take [0] because we sent 1 question, then zip() pairs each text, metadata, and distance
    matches = []
    for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
        matches.append({
            "text": doc,
            "source": meta["source"],
            "page": meta["page"],
            "distance": round(dist, 4),        # smaller distance = closer meaning
        })
    return matches

def get_stats():
    """Return total chunks and unique PDF filenames currently stored in ChromaDB."""
    count = collection.count()
    if count == 0:
        return 0, []
    metas = collection.get(include=["metadatas"])["metadatas"]
    sources = sorted({m["source"] for m in metas})  # set removes duplicates
    return count, sources


def clear_database():
    """Delete all stored chunks so the user can start fresh with new PDFs."""
    global collection
    client.delete_collection(name="docs")
    collection = client.get_or_create_collection(name="docs")


if __name__ == "__main__":
    # Quick test with 3 sample sentences (no PDFs needed yet)
    sample = [
        {"id": "t1", "text": "Python is used in AI.", "source": "notes.pdf", "page": 1},
        {"id": "t2", "text": "Plants make food using sunlight.", "source": "bio.pdf", "page": 4},
        {"id": "t3", "text": "Gradient descent updates weights to reduce loss.", "source": "ml.pdf", "page": 9},
    ]
    add_chunks(sample)

    for m in search("How do neural networks learn?", k=2):
        print(f"[{m['source']}, p.{m['page']}] (dist={m['distance']}): {m['text']}")

    # Delete fake test rows so chroma_db/ stays clean for real PDFs
    collection.delete(ids=["t1", "t2", "t3"])