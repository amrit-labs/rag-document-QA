def chunk_text(text, chunk_size=800, overlap=150):
    """Split a long text into overlapping pieces of about chunk_size characters."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])

        # reached the end of the text -> stop
        if end >= len(text):
            break

        # next chunk starts a little before this one ended
        start = end - overlap

    return chunks


def chunk_pages(pages, chunk_size=800, overlap=150):
    """Chunk every page and keep its source and page number with each chunk."""
    all_chunks = []

    for page in pages:
        pieces = chunk_text(page["text"], chunk_size, overlap)

        for i, piece in enumerate(pieces):
            all_chunks.append({
                "id": f"{page['source']}_p{page['page']}_c{i}",
                "text": piece,
                "page": page["page"],
                "source": page["source"],
            })

    return all_chunks


if __name__ == "__main__":
    from loader import load_folder

    pages = load_folder("data")
    chunks = chunk_pages(pages)

    print(f"\n{len(pages)} pages -> {len(chunks)} chunks")
    print("\nExample chunk:")
    print("  id:    ", chunks[0]["id"])
    print("  source:", chunks[0]["source"], "| page:", chunks[0]["page"])
    print("  length:", len(chunks[0]["text"]), "characters")
    print("  text:  ", chunks[0]["text"][:200], "...")