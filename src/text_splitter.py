
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


def split_documents(documents, chunk_size=1000, chunk_overlap=200):
    """
    Split extracted PDF documents into smaller chunks.
    Preserve the original metadata and page numbers.
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    chunks = []

    for document in documents:
        text_chunks = splitter.split_text(document["text"])

        for index, chunk in enumerate(text_chunks):
            metadata = document["metadata"].copy()
            metadata["chunk_index"] = index

            chunks.append(
                Document(
                    page_content=chunk,
                    metadata=metadata
                )
            )

    return chunks


if __name__ == "__main__":
    from document_loader import load_pdf

    documents = load_pdf("data/sample.pdf")

    chunks = split_documents(documents)

    print("Total PDF pages:", len(documents))
    print("Total chunks created:", len(chunks))

    if chunks:
        print("\nFirst chunk:")
        print("Source:", chunks[0].metadata["source"])
        print("Page:", chunks[0].metadata["page"])
        print("Chunk index:", chunks[0].metadata["chunk_index"])
        print("Text preview:", chunks[0].page_content[:300])
