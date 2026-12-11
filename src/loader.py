from pathlib import Path
from pypdf import PdfReader


def load_pdf(path):
    """Read one PDF and return a list of pages: [{"text", "page", "source"}]"""
    pages = []                          # empty list; we'll fill it with one dict per page
    reader = PdfReader(path)            # open the PDF
    file_name = Path(path).name         # "data/ml_notes.pdf" -> "ml_notes.pdf"

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

        if not text or not text.strip():    # page is blank or an image -> skip it
            continue

        text = " ".join(text.split())       # clean messy spaces/newlines

        pages.append({
            "text": text,
            "page": page_number,
            "source": file_name,
        })

    return pages