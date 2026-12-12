
from sentence_transformers import SentenceTransformer


class EmbeddingModel:

    def __init__(self):
        print("Loading embedding model...")
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def generate_embeddings(self, texts):
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        return embeddings


if __name__ == "__main__":

    embedding_model = EmbeddingModel()

    sample_texts = [
        "Financial statements provide information about income.",
        "A balance sheet shows assets and liabilities."
    ]

    vectors = embedding_model.generate_embeddings(sample_texts)

    print("\nNumber of embeddings:", len(vectors))
    print("Embedding dimensions:", vectors.shape)
