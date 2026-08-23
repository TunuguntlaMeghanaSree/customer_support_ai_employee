import os
import glob
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class RAGRetriever:

    def __init__(self, knowledge_base_path="../knowledge_base"):

        self.knowledge_base_path = knowledge_base_path

        # Load embedding model
        print("Loading embedding model...")
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

        # Load documents
        self.documents = []
        self.load_documents()

        # Create embeddings
        print("Creating embeddings...")
        embeddings = self.model.encode(
            self.documents,
            convert_to_numpy=True
        )

        # Create FAISS index
        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings.astype("float32"))

        print(f"RAG system ready! {len(self.documents)} documents indexed.")

    def load_documents(self):

        files = glob.glob(
            os.path.join(self.knowledge_base_path, "*.md")
        )

        for file in files:

            with open(file, "r", encoding="utf-8") as f:
                content = f.read()

            # Split FAQ into individual Q&A sections
            sections = content.split("\n\n")

            for section in sections:

                section = section.strip()

                if section and not section.endswith("FAQ"):
                    self.documents.append(section)

    def retrieve(self, query, top_k=3):

        # Convert query into embedding
        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True
        ).astype("float32")

        # Search FAISS
        distances, indices = self.index.search(
            query_embedding,
            top_k
        )

        results = []

        for distance, index in zip(distances[0], indices[0]):

            if index < len(self.documents):

                results.append({
                    "document": self.documents[index],
                    "distance": float(distance)
                })

        return results
    def check_confidence(self, query, threshold=0.60):  
        results = self.retrieve(query, top_k=1)

        if not results:
            return {
                "confidence": 0.0,
                "should_escalate": True
            }

        distance = results[0]["distance"]

        # Convert distance into a simple confidence score
        confidence = max(0, 1 - (distance / 2))

        should_escalate = confidence < threshold

        return {
            "confidence": confidence,
            "should_escalate": should_escalate
        }


if __name__ == "__main__":

    retriever = RAGRetriever()

    while True:

        query = input("\nEnter your question (or type 'exit'): ")

        if query.lower() == "exit":
            break

        confidence_result = retriever.check_confidence(query)

        confidence = confidence_result["confidence"]

        print("\nConfidence:", round(confidence * 100, 2), "%")

        if confidence_result["should_escalate"]:

            print("⚠️ HUMAN ESCALATION")
            print("Reason: Low confidence / out-of-scope question")

        else:

            results = retriever.retrieve(query, top_k=1)

            print("\n✅ Relevant knowledge found:")
            print(results[0]["document"])