
import pdfplumber
from pathlib import Path


def load_pdf(file_path):
    """
    Extract text from a PDF while preserving page numbers.
    """

    documents = []
    pdf_path = Path(file_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")

    with pdfplumber.open(pdf_path) as pdf:

        for page_number, page in enumerate(pdf.pages, start=1):
            text = page.extract_text()

            if text and text.strip():
                documents.append({
                    "text": text.strip(),
                    "metadata": {
                        "source": pdf_path.name,
                        "page": page_number,
                        "doc_type": "financial_document"
                    }
                })

    return documents



if __name__ == "__main__":
    file_path = "data/sample.pdf"

    documents = load_pdf(file_path)

    print(f"Total pages extracted: {len(documents)}")

    for doc in documents[:2]:
        print("\nPage:", doc["metadata"]["page"])
        print("Source:", doc["metadata"]["source"])
        print("Text preview:", doc["text"][:300])
