
import chromadb
from pathlib import Path
from embeddings import EmbeddingModel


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

        ids = [f"chunk_{i}" for i in range(len(chunks))]

        metadatas = [chunk.metadata for chunk in chunks]

        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings.tolist(),
            metadatas=metadatas
        )

        print(f"Successfully stored {len(chunks)} chunks.")

    def search(self, query, n_results=5):
        query_embedding = self.embedding_model.generate_embeddings(
            [query]
        )

        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=min(n_results, self.collection.count())
        )

        return results



if __name__ == "__main__":
    from document_loader import load_pdf
    from text_splitter import split_documents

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
