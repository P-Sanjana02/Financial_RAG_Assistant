
from src.vector_store import VectorStore
from src.llm import LocalLLM


class RAGPipeline:

    def __init__(self):
        print("Initializing Financial RAG Assistant...")

        self.vector_store = VectorStore()
        self.llm = LocalLLM()

        print("Financial RAG Assistant initialized!")

    def retrieve_context(self, question, n_results=5):

        results = self.vector_store.search(
            question,
            n_results=n_results
        )

        retrieved_documents = []

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]

        seen_chunks = set()

        for text, metadata in zip(documents, metadatas):

            metadata = metadata or {}

            source = metadata.get("source", "Unknown Document")
            page = metadata.get("page", "Unknown")
            chunk_index = metadata.get("chunk_index", 0)

            # Avoid duplicate chunks
            chunk_key = (source, page, chunk_index)

            if chunk_key in seen_chunks:
                continue

            seen_chunks.add(chunk_key)

            retrieved_documents.append({
                "text": text,
                "source": source,
                "page": page
            })

        return retrieved_documents

    def build_prompt(self, question, retrieved_documents):

        context_parts = []

        for index, document in enumerate(
            retrieved_documents, start=1
        ):

            context_parts.append(
                f"EXCERPT {index}\n"
                f"CONTENT:\n{document['text']}"
            )

        context = "\n\n".join(context_parts)

        prompt = f"""
You are a Financial Document Question Answering Assistant.

Answer the question using ONLY the information in the document excerpts.

Rules:
1. Do not use outside knowledge.
2. Do not invent facts, numbers, dates, or names.
3. If the excerpts do not contain enough information,
   respond with exactly I_DONT_KNOW.
4. Give a clear and concise answer.
5. Do not provide investment advice.

DOCUMENT EXCERPTS:

{context}

QUESTION:

{question}

ANSWER:
"""

        return prompt

    def add_citations(self, answer, retrieved_documents):

        citations = []

        for document in retrieved_documents:

            source = document["source"]
            page = document["page"]

            citation = f"[{source}, Page {page}]"

            if citation not in citations:
                citations.append(citation)

        if not citations:
            return "I_DONT_KNOW"

        citation_text = " ".join(citations)

        return f"{answer}\n\nSources: {citation_text}"

    def ask(self, question):

        if not question or not question.strip():
            return "Please enter a question."

        print("\nRetrieving relevant document information...")

        retrieved_documents = self.retrieve_context(question)

        if not retrieved_documents:
            return "I_DONT_KNOW"

        prompt = self.build_prompt(
            question,
            retrieved_documents
        )

        print("Generating answer...")

        answer = self.llm.generate(
            prompt,
            max_new_tokens=300
        )

        answer = answer.strip()

        print("\nDEBUG - Raw LLM Response:")
        print(repr(answer))

        if not answer:
            return "I_DONT_KNOW"

        if "I_DONT_KNOW" in answer.upper():
            return "I_DONT_KNOW"

        # Add citations from retrieved document metadata
        final_answer = self.add_citations(
            answer,
            retrieved_documents
        )

        return final_answer


if __name__ == "__main__":

    rag = RAGPipeline()

    print("\nFinancial RAG Assistant is ready!")

    while True:

        question = input(
            "\nEnter your financial question (type 'exit' to quit): "
        ).strip()

        if question.lower() in ("exit", "quit"):
            print("Exiting Financial RAG Assistant.")
            break

        answer = rag.ask(question)

        print("\nAnswer:")
        print(answer)
