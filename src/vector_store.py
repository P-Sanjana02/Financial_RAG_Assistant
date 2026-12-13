
import chromadb
import hashlib

from src.embeddings import EmbeddingModel


class VectorStore:

    def __init__(self):
        self.client = chromadb.PersistentClient(
            path="chroma_db"
        )

        self.collection = self.client.get_or_create_collection(
            name="fin_kb",
            metadata={"hnsw:space": "cosine"}
        )

        self.embedding_model = EmbeddingModel()

    def add_documents(self, chunks):
        if not chunks:
            raise ValueError("No document chunks provided.")

        texts = [chunk.page_content for chunk in chunks]

        embeddings = self.embedding_model.generate_embeddings(texts)

        metadatas = [chunk.metadata for chunk in chunks]

        # Generate unique, repeatable IDs for document chunks.
        ids = []

        for chunk in chunks:
            metadata = chunk.metadata

            unique_text = (
                f"{metadata.get('source', 'document')}|"
                f"{metadata.get('page', 0)}|"
                f"{metadata.get('chunk_index', 0)}|"
                f"{chunk.page_content}"
            )

            chunk_id = hashlib.sha256(
                unique_text.encode("utf-8")
            ).hexdigest()

            ids.append(chunk_id)

        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings.tolist(),
            metadatas=metadatas
        )

        print(f"Successfully stored {len(chunks)} chunks.")

    def search(self, query, n_results=5):

        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        total_documents = self.collection.count()

        if total_documents == 0:
            return {
                "documents": [[]],
                "metadatas": [[]],
                "distances": [[]],
                "ids": [[]]
            }

        query_embedding = self.embedding_model.generate_embeddings(
            [query]
        )

        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=min(n_results, total_documents)
        )

        return results


if __name__ == "__main__":

    from src.document_loader import load_pdf
    from src.text_splitter import split_documents

    print("Loading PDF...")

    documents = load_pdf("data/sample.pdf")

    print("Splitting PDF into chunks...")

    chunks = split_documents(documents)

    print("Initializing vector database...")

    vector_store = VectorStore()

    print("Storing document chunks...")

    vector_store.add_documents(chunks)

    print("\nTesting similarity search...")

    results = vector_store.search(
        "What information is included in financial statements?",
        n_results=3
    )

    for i, text in enumerate(results["documents"][0], start=1):
        print(f"\nResult {i}:")
        print(text[:300])
