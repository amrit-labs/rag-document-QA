from pathlib import Path
from pypdf import PdfReader


def load_pdf(path):
    """Read one PDF and return a list of pages: [{"text", "page", "source"}]"""
    pages = []
    reader = PdfReader(path)
    file_name = Path(path).name

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

        # skip blank pages or pages that are only images
        if not text or not text.strip():
            continue

        # remove extra spaces and line breaks
        text = " ".join(text.split())

        pages.append({
            "text": text,
            "page": page_number,
            "source": file_name,
        })

    return pages


def load_folder(folder="data"):
    """Load every PDF inside a folder and return all pages combined."""
    all_pages = []

    for pdf_path in Path(folder).glob("*.pdf"):
        pages = load_pdf(pdf_path)
        print(f"  {pdf_path.name}: {len(pages)} pages loaded")
        all_pages.extend(pages)

    return all_pages


if __name__ == "__main__":
    pages = load_folder("data")
    print(f"\nTotal: {len(pages)} pages loaded")

    if pages:
        first = pages[0]
        print(f"\nFirst page -> {first['source']}, page {first['page']}")
        print(first["text"][:300])